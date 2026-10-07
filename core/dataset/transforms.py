"""4시행 평균(pseudo-trial) 만들기와 채널별 표준화."""

from typing import Dict, List, Tuple
import numpy as np
from .splits import stable_seed


def make_pseudo_trials(
    x: np.ndarray, y: np.ndarray, indices: np.ndarray, size: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """``indices`` 안의 시행만으로 같은 클래스 ``size``개씩 무작위로 묶어 평균한다.

    size=0이면 원래 시행을 그대로 돌려준다. 클래스별로 나누어떨어지지 않는 나머지는 버린다.
    """
    indices = np.asarray(indices, dtype=int)
    if size == 0:
        return x[indices], y[indices]
    rng = np.random.default_rng(seed)
    averaged, labels = [], []
    for label in np.unique(y[indices]):
        members = rng.permutation(indices[y[indices] == label])
        usable = len(members) // size * size
        if usable == 0:
            raise ValueError(f"Class {label} has {len(members)} trials, fewer than pseudo_trial_size={size}")
        groups = members[:usable].reshape(-1, size)
        averaged.append(x[groups].mean(axis=1))
        labels.append(np.full(len(groups), label, dtype=y.dtype))
    return np.concatenate(averaged).astype(np.float32), np.concatenate(labels)


def fixed_groupings(x: np.ndarray, y: np.ndarray, indices: np.ndarray, size: int, repeats: int,
                    seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """같은 시행을 repeats가지로 묶어 이어 붙인다 (검증·클래스 중심용, 끝까지 고정)."""
    repeats = repeats if size else 1
    groups = [make_pseudo_trials(x, y, indices, size, stable_seed(seed, r)) for r in range(repeats)]
    return np.concatenate([g[0] for g in groups]), np.concatenate([g[1] for g in groups])


def fit_standardizer(x: np.ndarray, train: np.ndarray) -> Dict[str, List[float]]:
    """train 원래 시행으로 채널별 평균·표준편차를 구한다 (시행과 시간 축을 함께 모음)."""
    data = x[train]
    return {
        "mean": data.mean(axis=(0, 2), dtype=np.float64).tolist(),
        "std": np.maximum(data.std(axis=(0, 2), dtype=np.float64), 1e-6).tolist(),
    }


def standardize(x: np.ndarray, state: Dict[str, List[float]]) -> np.ndarray:
    mean = np.asarray(state["mean"], np.float32)[None, :, None]
    std = np.asarray(state["std"], np.float32)[None, :, None]
    return np.ascontiguousarray((x - mean) / std, dtype=np.float32)
