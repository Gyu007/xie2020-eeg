"""학습용 torch Dataset: 분류(ClassificationDataset)와 교차 대조 학습(ContrastiveDataset).

두 클래스 모두 한 분할(train/validation/test)의 **원래 시행 번호 안에서만** 같은 클래스 시행을 묶어
4시행 평균 입력(pseudo-trial)을 만든다. 묶는 방식은 ``regroup``에 넘긴 seed로 정해지므로,
train처럼 epoch마다 새로 묶을 때는 epoch마다 새 seed로 ``regroup``을 부르고,
검증처럼 여러 가지 묶음을 고정할 때는 seed 여러 개를 한 번에 넘긴다.
"""

from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from .transforms import make_pseudo_trials, standardize

class ClassificationDataset(Dataset):
    """한 분할의 4시행 평균 입력과 라벨을 (x, y) 텐서로 돌려준다.

    x: 시행 x 채널 x 시간 (원래 시행), y: 시행별 클래스 번호, indices: 이 분할의 원래 시행 번호
    pseudo_size: 몇 시행씩 평균할지 (0이면 원래 시행 그대로)
    standardizer: {"mean", "std"} (채널별). 주면 묶은 뒤에 표준화한다. x가 이미 표준화되어 있으면 None
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, indices: np.ndarray, pseudo_size: int,
                 standardizer: Optional[Dict] = None) -> None:
        self.x, self.y, self.indices = x, y, np.asarray(indices, dtype=int)
        self.pseudo_size, self.standardizer = pseudo_size, standardizer
        self.inputs: Optional[torch.Tensor] = None
        self.labels: Optional[torch.Tensor] = None

    def regroup(self, seeds: Sequence[int]) -> "ClassificationDataset":
        """seed마다 한 가지씩 묶어 이어 붙인다 (seed가 여러 개면 여러 가지 묶음을 함께 쓴다)."""
        groups = [make_pseudo_trials(self.x, self.y, self.indices, self.pseudo_size, seed) for seed in seeds]
        x, y = np.concatenate([g[0] for g in groups]), np.concatenate([g[1] for g in groups])
        if self.standardizer is not None:
            x = standardize(x, self.standardizer)
        self.inputs, self.labels = torch.from_numpy(x), torch.from_numpy(y)
        return self

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.labels[index]


class ContrastiveDataset(Dataset):
    """교차 대조 학습용: 심상 train 입력을 한 항목씩 돌려주고, 같은 epoch의 지각 train 입력 전체는
    ``perception_set()``으로 돌려준다.

    지각과 심상은 같은 시행이 아니라 클래스로만 짝지으므로, 학습할 때 심상 배치마다 지각 입력 전체
    (클래스당 여러 개)를 함께 넣어 모든 심상 입력이 같은 클래스의 지각 짝을 갖게 한다.
    per/img: {"x": 시행 x 채널 x 시간 (표준화된 입력), "y", "split": {"train", ...}, "pseudo_size"}
    """

    def __init__(self, per: Dict, img: Dict) -> None:
        self.per, self.img = per, img
        self.per_inputs: Optional[torch.Tensor] = None
        self.per_labels: Optional[torch.Tensor] = None
        self.inputs: Optional[torch.Tensor] = None
        self.labels: Optional[torch.Tensor] = None

    def regroup(self, per_seed: int, img_seed: int) -> "ContrastiveDataset":
        """두 과제의 train 입력을 각각의 seed로 새로 묶는다 (epoch마다 부른다)."""
        per_x, per_y = make_pseudo_trials(self.per["x"], self.per["y"], self.per["split"]["train"],
                                          self.per["pseudo_size"], per_seed)
        img_x, img_y = make_pseudo_trials(self.img["x"], self.img["y"], self.img["split"]["train"],
                                          self.img["pseudo_size"], img_seed)
        self.per_inputs, self.per_labels = torch.from_numpy(per_x), torch.from_numpy(per_y)
        self.inputs, self.labels = torch.from_numpy(img_x), torch.from_numpy(img_y)
        return self

    def perception_set(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """이번 epoch의 지각 train 입력 전체와 라벨."""
        return self.per_inputs, self.per_labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.labels[index]


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, generator: torch.Generator) -> DataLoader:
    """미니배치 DataLoader. 섞기 순서는 ``generator``로 고정한다."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
