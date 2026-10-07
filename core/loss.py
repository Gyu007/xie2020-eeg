"""학습 손실 함수 (nn.Module)."""

import torch
from torch import nn
from torch.nn import functional as F


class SupervisedContrastiveLoss(nn.Module):
    """클래스 단위 교차 대조 손실 (supervised contrastive를 두 과제 사이에 적용).

    지각과 심상은 같은 시행이 아니므로 클래스로만 짝짓는다. 심상 입력 i마다 지각 입력 전체에 대한
    softmax를 구하고, 같은 클래스 지각 입력들의 log 확률 평균을 높인다. symmetric이면 지각 → 심상
    방향도 더해 평균한다 (배치에 같은 클래스 심상 입력이 없는 지각 입력은 그 방향에서 뺀다).

    temperature: 온도 τ (작을수록 가까운 쌍을 더 강하게 구분)
    호출: loss(z_img, y_img, z_per, y_per)  — z_*: 정규화 전 임베딩, y_*: 클래스 번호
    """

    def __init__(self, temperature: float, symmetric: bool = True) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature, self.symmetric = temperature, symmetric

    @staticmethod
    def _directional(logits: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
        """기준(행)마다 양성(같은 클래스) log 확률의 평균에 음수를 붙여 평균한다. 양성이 없는 행은 뺀다."""
        keep = positive.sum(1) > 0
        log_prob = F.log_softmax(logits[keep], dim=1)
        return -((log_prob * positive[keep]).sum(1) / positive[keep].sum(1)).mean()

    def forward(self, z_img: torch.Tensor, y_img: torch.Tensor, z_per: torch.Tensor,
                y_per: torch.Tensor) -> torch.Tensor:
        z_img, z_per = F.normalize(z_img, dim=1), F.normalize(z_per, dim=1)
        logits = z_img @ z_per.T / self.temperature              # 심상 x 지각
        positive = (y_img[:, None] == y_per[None, :]).float()
        loss = self._directional(logits, positive)
        if self.symmetric:
            loss = 0.5 * (loss + self._directional(logits.T, positive.T))
        return loss
