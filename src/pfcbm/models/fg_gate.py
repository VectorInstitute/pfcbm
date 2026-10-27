"""Soft foreground gate: per-patch FG probability from DINOv3 features."""

from __future__ import annotations

import torch
import torch.nn as nn


class SoftForegroundGate(nn.Module):
    """Per-patch soft foreground probability.

    The module is deliberately tiny (two linear layers + LayerNorm) because
    the bulk of the foreground signal is already in DINOv3's patch tokens;
    we're only fitting a 1-D classifier on top of frozen features.

    Forward returns ``(gate, gate_logits)`` so the trainer can apply BCE on
    logits directly against the cached bbox mask.
    """

    def __init__(self, feat_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, patch_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if patch_features.ndim != 3:
            raise ValueError(
                f"patch_features must be [B, N, D]; got {patch_features.shape}"
            )
        logits = self.mlp(self.norm(patch_features)).squeeze(-1)
        return torch.sigmoid(logits), logits
