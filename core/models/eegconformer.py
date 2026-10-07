"""EEG-Conformer (Song et al., 2023)를 TFR·전압 입력에 맞춘 작은 변형 (입력: 배치 x 채널 x 시간)."""

import torch
from torch import nn

from .layers import check_input, pool_time_bins


class EEGConformer(nn.Module):
    """시간·공간 합성곱으로 토큰을 만든 뒤 Transformer 인코더를 거쳐 분류한다."""

    def __init__(
        self, n_channels: int, n_classes: int, temporal_kernel: int, dropout: float = 0.25,
        dim: int = 40, heads: int = 4, depth: int = 2, pool: int = 5, stride: int = 2,
        ff_mult: int = 4, positional_encoding: bool = True, n_bins: int = 4,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.n_channels, self.n_bins = n_channels, n_bins
        self.positional_encoding = positional_encoding
        self.minimum_times = pool + stride * (n_bins - 1)
        self.tokenize = nn.Sequential(
            nn.Conv2d(1, dim, (1, temporal_kernel), padding=(0, temporal_kernel // 2), bias=False),
            nn.Conv2d(dim, dim, (n_channels, 1), bias=False),
            nn.BatchNorm2d(dim), nn.ELU(), nn.AvgPool2d((1, pool), (1, stride)), nn.Dropout(dropout),
            nn.Conv2d(dim, dim, 1),
        )
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, heads, dim_feedforward=dim * ff_mult, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.embedding_dim = dim * n_bins
        self.classifier = nn.Linear(self.embedding_dim, n_classes)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """예전 체크포인트의 하위 층 이름(embed.*)을 지금 이름(tokenize.*)으로 바꿔 읽는다."""
        for key in [k for k in state_dict if k.startswith(prefix + "embed.")]:
            state_dict[prefix + "tokenize." + key[len(prefix + "embed."):]] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @staticmethod
    def sinusoidal_encoding(n_tokens: int, dim: int, device, dtype) -> torch.Tensor:
        """Transformer 원 논문의 사인·코사인 위치 부호 (토큰 x dim)."""
        positions = torch.arange(n_tokens, device=device, dtype=dtype)[:, None]
        rates = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-torch.log(torch.tensor(10000.0)) / dim))
        encoding = torch.zeros(n_tokens, dim, device=device, dtype=dtype)
        encoding[:, 0::2] = torch.sin(positions * rates)
        encoding[:, 1::2] = torch.cos(positions * rates[: encoding[:, 1::2].shape[1]])
        return encoding

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """분류층 앞의 임베딩 (배치 x embedding_dim)."""
        check_input(x, self.n_channels, self.minimum_times)
        tokens = self.tokenize(x.unsqueeze(1)).squeeze(2).transpose(1, 2)  # 배치 x 토큰 x dim
        if self.positional_encoding:
            tokens = tokens + self.sinusoidal_encoding(*tokens.shape[1:], tokens.device, tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens)
        return pool_time_bins(self.norm(tokens).transpose(1, 2), self.n_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))

    def constrain_weights(self) -> None:
        """EEGNet과 같은 호출 방식을 위한 빈 함수 (제약 없음)."""
