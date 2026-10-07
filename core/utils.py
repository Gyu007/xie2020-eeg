"""여러 학습 스크립트와 평가에서 함께 쓰는 도구: seed·장치, 해시, JSON 저장."""

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, List

import numpy as np
import torch


def config_hash(value: Any, length: int = 8) -> str:
    """설정 사전의 짧은 해시. 같은 설정이면 같은 결과 폴더를 쓰게 한다."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:length]


def source_hash(paths: List[Path], length: int = 8) -> str:
    """학습에 쓰인 코드 파일들의 내용 해시. 코드가 한 글자라도 바뀌면 값이 달라진다."""
    digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}
    return config_hash(digests, length)


def write_json(path: Path, value: Any) -> None:
    """임시 파일에 쓰고 이름을 바꿔, 중간에 멈춰도 망가진 파일이 남지 않게 한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def resolve_device(name: str) -> torch.device:
    """"auto"이면 GPU가 있을 때 cuda, 없으면 cpu."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def set_seed(seed: int, deterministic: bool) -> torch.Generator:
    """Python, NumPy, PyTorch seed를 고정한다. deterministic이면 GPU 연산 순서도 고정한다."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
