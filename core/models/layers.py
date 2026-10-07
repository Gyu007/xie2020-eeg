"""모델을 이루거나 감싸는 부품: 시간 구간 평균, 입력 모양 검사, 투영층, 인코더 고정 분류기."""

import torch
from torch import nn
from torch.nn import functional as F


def pool_time_bins(x: torch.Tensor, n_bins: int) -> torch.Tensor:
    """배치 x 특징 x 시간의 시간축을 겹치지 않는 n_bins개 구간으로 평균하고 펼친다.

    나누어떨어지지 않고 남는 끝부분은 버린다.
    """
    width = x.shape[-1] // n_bins
    if width < 1:
        raise ValueError(f"Time length {x.shape[-1]} after the backbone is shorter than n_bins={n_bins}")
    return F.avg_pool1d(x[..., : width * n_bins], width).flatten(1)


def check_input(x: torch.Tensor, n_channels: int, minimum_times: int) -> None:
    if x.ndim != 3 or x.shape[1] != n_channels or x.shape[2] < minimum_times:
        raise ValueError(
            f"Expected input [batch, {n_channels}, time >= {minimum_times}], got {tuple(x.shape)}"
        )


class ProjectionHead(nn.Module):
    """임베딩을 대조 학습 공간으로 옮기는 2층 MLP."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, in_dim), nn.ReLU(), nn.Linear(in_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FrozenEncoderClassifier(nn.Module):
    """probe용: 인코더는 고정(항상 평가 모드), 분류층만 학습한다."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        for parameter in self.encoder.classifier.parameters():
            parameter.requires_grad_(True)

    def train(self, mode: bool = True) -> "FrozenEncoderClassifier":
        super().train(mode)
        self.encoder.eval()  # BatchNorm 통계·드롭아웃을 고정한다
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def constrain_weights(self) -> None:
        """인코더가 고정이므로 제약할 가중치가 없다."""
