"""분류 학습과 대조 학습 2단계(probe/finetune)가 함께 쓰는 학습 부품: 한 epoch 돌리기, 체크포인트 비교."""

from typing import Dict, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """한 epoch를 돈다. optimizer를 주면 학습, 주지 않으면 평가만 한다."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                model.constrain_weights()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            count += len(yb)
    return {"loss": total_loss / count, "accuracy": correct / count}


def is_better(val: Dict[str, float], best: Dict[str, float], metric: str) -> bool:
    """검증 결과가 지금까지의 최고보다 나은지 판단한다.

    accuracy: 정확도가 높으면 더 좋고, 같으면 손실이 낮은 쪽. loss: 손실이 낮은 쪽.
    """
    if metric == "accuracy":
        return (val["accuracy"], -val["loss"]) > (best["accuracy"], -best["loss"])
    if metric == "loss":
        return val["loss"] < best["loss"]
    raise ValueError(f"training.selection_metric must be accuracy or loss, got {metric!r}")
