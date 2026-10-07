"""전처리 결과 폴더에서 참가자 찾기와 참가자 간 metadata 일치 확인."""

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
from ..preprocessing import load_metadata

def discover_preprocessed_subjects(data_dir: Path, requested: Optional[Iterable[str]] = None) -> List[Path]:
    """전처리 결과 폴더(``subjXX/metadata.json``이 있는 폴더) 목록을 이름순으로 돌려준다.

    ``requested``를 주면 그 참가자만, 주지 않으면 ``data_dir`` 안의 전부를 찾는다.
    """
    available = sorted(
        path for path in data_dir.glob("subj[0-9][0-9]")
        if (path / "metadata.json").exists()
    )
    if not available:
        raise FileNotFoundError(
            f"No preprocessed subjXX folders under {data_dir}. Run script/preprocess.py first."
        )
    if requested:
        names = {path.name: path for path in available}
        missing = [name for name in requested if name not in names]
        if missing:
            raise FileNotFoundError(f"Requested subjects not found in {data_dir}: {missing}")
        return [names[name] for name in sorted(set(requested))]
    return available


def check_consistent_metadata(subject_dirs: List[Path]) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """모든 참가자의 채널 순서와 시간축이 같은지 확인하고, 그 값을 돌려준다.

    반환: (채널 이름 목록, {"per": 지각 시간축, "img": 심상 시간축})
    """
    reference = load_metadata(subject_dirs[0])
    for subject_dir in subject_dirs[1:]:
        metadata = load_metadata(subject_dir)
        for key in ("channel_names", "times", "config"):
            if metadata[key] != reference[key]:
                raise ValueError(f"{key} differs between {subject_dirs[0].name} and {subject_dir.name}")
    times = {task: np.asarray(values, dtype=np.float64) for task, values in reference["times"].items()}
    return reference["channel_names"], times
