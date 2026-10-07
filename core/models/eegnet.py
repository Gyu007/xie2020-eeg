"""EEGNet (Lawhern et al., 2018)을 TFR·전압 입력에 맞춘 변형 (입력: 배치 x 채널 x 시간)."""

import torch
from torch import nn

from .layers import check_input, pool_time_bins


class EEGNet(nn.Module):
    """시간 합성곱 → 채널별 공간 합성곱 → 분리 합성곱 → 시간 구간 평균 → 선형 분류."""

    def __init__(
        self, n_channels: int, n_classes: int, temporal_kernel: int, separable_kernel: int,
        dropout: float = 0.25, f1: int = 8, d: int = 2, f2: int = 16,
        pool1: int = 2, pool2: int = 2, n_bins: int = 4,
    ) -> None:
        super().__init__()
        self.n_channels, self.n_bins = n_channels, n_bins
        self.minimum_times = pool1 * pool2 * n_bins
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, (1, temporal_kernel), padding=(0, temporal_kernel // 2), bias=False),
            nn.BatchNorm2d(f1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * d), nn.ELU(), nn.AvgPool2d((1, pool1)), nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, separable_kernel), groups=f1 * d,
                      padding=(0, separable_kernel // 2), bias=False),
            nn.Conv2d(f1 * d, f2, 1, bias=False),
            nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, pool2)), nn.Dropout(dropout),
        )
        self.embedding_dim = f2 * n_bins
        self.classifier = nn.Linear(self.embedding_dim, n_classes)

    def constrain_weights(self) -> None:
        """EEGNet 원 논문처럼 공간 필터마다 가중치 크기(노름)를 1 이하로 묶는다."""
        with torch.no_grad():
            weight = self.spatial[0].weight
            norm = weight.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1)
            weight.mul_(torch.clamp(1.0 / norm, max=1.0))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """분류층 앞의 임베딩 (배치 x embedding_dim)."""
        check_input(x, self.n_channels, self.minimum_times)
        x = self.separable(self.spatial(self.temporal(x.unsqueeze(1))))  # 배치 x f2 x 1 x 시간
        return pool_time_bins(x.squeeze(2), self.n_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))
