"""모델을 만들고, 불러오고, 돌리는 함수."""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .eegconformer import EEGConformer
from .eegnet import EEGNet


def seconds_to_odd_samples(seconds: float, sfreq: float) -> int:
    """초를 표본 수로 바꾸고, 앞뒤로 같은 길이를 채울 수 있게 홀수로 맞춘다."""
    samples = max(1, int(round(seconds * sfreq)))
    return samples if samples % 2 else samples + 1


def build_model(model_cfg: Dict[str, Any], n_channels: int, n_classes: int, sfreq: float) -> nn.Module:
    """model yaml(name, params)과 입력 크기로 모델을 만든다. 초 단위 커널은 표본 수로 바꾼다."""
    params = dict(model_cfg["params"])
    for key in [k for k in params if k.endswith("_kernel_s")]:
        params[key[: -len("_s")]] = seconds_to_odd_samples(params.pop(key), sfreq)
    classes = {"eegnet": EEGNet, "eegconformer": EEGConformer}
    if model_cfg["name"] not in classes:
        raise ValueError(f"model.name must be one of {list(classes)}, got {model_cfg['name']!r}")
    return classes[model_cfg["name"]](n_channels=n_channels, n_classes=n_classes, **params)


def load_pretrained_perception(run_dir: Path, x_per: np.ndarray, n_classes: int, sfreq: float,
                               recorded_input: Dict[str, Any], device: torch.device) -> Tuple[nn.Module, Dict]:
    """train_classifier의 지각 fold 폴더에서 인코더(고정)와 표준화 값을 읽는다."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    differs = [key for key in ("shape", "channel_names", "preprocessing", "times")
               if json.loads(json.dumps(recorded_input[key])) != manifest["input"][key]]
    if differs:
        raise ValueError(f"Perception input differs from the checkpoint's training input ({run_dir}): {differs}")
    encoder = build_model(manifest["model"], x_per.shape[1], n_classes, sfreq).to(device)
    encoder.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model_state"])
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    state = json.loads((run_dir / "standardizer.json").read_text(encoding="utf-8"))
    return encoder, state


@torch.no_grad()
def embed_all(encoder: nn.Module, head: Optional[nn.Module], x: np.ndarray, device: torch.device,
              batch_size: int = 512) -> torch.Tensor:
    """평가 모드로 임베딩(투영층이 있으면 투영 뒤)을 한꺼번에 구한다."""
    encoder.eval()
    if head is not None:
        head.eval()
    parts = []
    for start in range(0, len(x), batch_size):
        z = encoder.embed(torch.from_numpy(x[start:start + batch_size]).to(device))
        parts.append(head(z) if head is not None else z)
    return torch.cat(parts)


@torch.no_grad()
def predict(model: torch.nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    outputs = [model(torch.from_numpy(x[i:i + batch_size]).to(device)).argmax(1).cpu().numpy()
               for i in range(0, len(x), batch_size)]
    return np.concatenate(outputs)


def class_prototypes(z: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """클래스별 평균 임베딩을 정규화해 돌려준다 (클래스 x 차원)."""
    z = F.normalize(z, dim=1)
    prototypes = torch.stack([z[y == c].mean(0) for c in range(n_classes)])
    return F.normalize(prototypes, dim=1)


def prototype_predict(z: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """코사인 유사도가 가장 큰 클래스 중심으로 예측한다."""
    return (F.normalize(z, dim=1) @ prototypes.T).argmax(1)
