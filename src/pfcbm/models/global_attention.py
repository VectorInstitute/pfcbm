"""Global-token cross-attention over foreground patch tokens.

Mirrors PartAttention but has no spatial (Gaussian) prior and returns no
centroids. These tokens aggregate global foreground context for concepts like
size or shape that are not tied to a specific anatomical part.

When ``num_global_tokens == 0`` the module is disabled and forward returns
``(None, None)``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalTokenAttention(nn.Module):
    """Cross-attention producing G global tokens from foreground patch tokens.

    No per-token Gaussian spatial prior is used: global tokens attend freely
    over all foreground patches, gated only by the soft foreground mask. This
    is intentional -- global concepts (size, shape) are not meant to localize.
    """

    def __init__(
        self,
        feat_dim: int,
        num_global_tokens: int,
        d_attn: int = 384,
    ) -> None:
        super().__init__()
        self.num_global_tokens = num_global_tokens
        self.d_attn = d_attn
        self.enabled = num_global_tokens > 0

        if self.enabled:
            self.global_queries = nn.Parameter(
                torch.randn(num_global_tokens, feat_dim) * 0.02
            )
            self.W_q = nn.Linear(feat_dim, d_attn, bias=False)
            self.W_k = nn.Linear(feat_dim, d_attn, bias=False)
            self.W_v = nn.Linear(feat_dim, d_attn, bias=False)
            self.norm = nn.LayerNorm(d_attn)

    def forward(
        self,
        patch_features: torch.Tensor,
        gate: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            patch_features: ``[B, N, D]``
            gate:           ``[B, N]`` in ``[0, 1]``

        Returns:
            global_tokens: ``[B, G, d_attn]`` or ``None`` when disabled
            attn:          ``[B, G, N]`` post-softmax or ``None`` when disabled
        """
        if not self.enabled:
            return None, None

        if patch_features.ndim != 3:
            raise ValueError(patch_features.shape)
        B, N, D = patch_features.shape
        if gate.shape != (B, N):
            raise ValueError(f"gate {gate.shape} != expected ({B}, {N})")

        K = self.W_k(patch_features)
        V = self.W_v(patch_features)
        Q = self.W_q(self.global_queries).unsqueeze(0).expand(B, -1, -1)

        scores = torch.einsum("bgd,bnd->bgn", Q, K) / (self.d_attn ** 0.5)
        scores = scores + torch.log(gate.unsqueeze(1) + 1e-6)
        attn = F.softmax(scores, dim=-1)

        global_tokens = self.norm(torch.einsum("bgn,bnd->bgd", attn, V))
        return global_tokens, attn
