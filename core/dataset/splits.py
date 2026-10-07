"""원래 시행을 fold마다 train / validation / test로 나누기, 이름으로 seed 만들기."""

import hashlib
from typing import Any, Dict, List
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

PARTS = ("train", "validation", "test")


def stable_seed(seed: int, *parts: Any) -> int:
    """기준 seed와 이름들(참가자, 과제, fold 등)로 항상 같은 seed를 만든다.

    Python의 ``hash``와 달리 실행할 때마다 바뀌지 않는다.
    """
    digest = hashlib.sha256("|".join(map(str, (seed, *parts))).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def make_splits(y: np.ndarray, n_folds: int, validation_fraction: float, seed: int) -> List[Dict[str, np.ndarray]]:
    """원래 시행 번호를 fold마다 train / validation / test로 나눈다 (모두 층화)."""
    if n_folds < 2 or not 0 < validation_fraction < 1:
        raise ValueError("n_folds >= 2 and 0 < validation_fraction < 1 are required")
    outer = StratifiedKFold(n_folds, shuffle=True, random_state=stable_seed(seed, "outer") % (2**32 - 1))
    splits = []
    for fold, (development, test) in enumerate(outer.split(np.zeros(len(y)), y)):
        train, validation = train_test_split(
            development, test_size=validation_fraction, stratify=y[development],
            random_state=stable_seed(seed, "validation", fold) % (2**32 - 1),
        )
        split = {"train": np.sort(train), "validation": np.sort(validation), "test": np.sort(test)}
        sets = [set(split[part].tolist()) for part in PARTS]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise AssertionError("Trials overlap between train/validation/test")
        splits.append(split)
    return splits
