"""Top-k accuracy helpers."""

from __future__ import annotations

import torch


def top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 1) -> float:
    """Fraction of examples where the true class is in the top-k predictions."""
    if logits.ndim != 2:
        raise ValueError(logits.shape)
    if targets.ndim != 1:
        raise ValueError(targets.shape)
    k = min(k, logits.shape[1])
    _, pred = logits.topk(k=k, dim=1, largest=True, sorted=True)
    correct = (pred == targets.unsqueeze(1)).any(dim=1)
    return float(correct.float().mean().item())
