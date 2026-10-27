"""Part-query cross-attention over DINOv3 patch tokens.

One query per anatomical part. The soft FG gate is injected additively in
log-space so that low-FG patches receive exponentially downweighted
attention without the NaN hazards of hard masking.

When ``use_spatial_prior=True``, a learnable 2D Gaussian per part is
added to the attention logits:

.. math::
    \\mathrm{scores}_{k,i} = Q_k K_i^\\top / \\sqrt{d}
        + \\log(g_i + \\varepsilon)
        + \\log \\mathcal{N}(c_i;\\, \\mu_k,\\, \\sigma_k^2 I)

where :math:`c_i` are the 2-D patch coordinates (``patch_coords``),
:math:`\\mu_k` is initialized from mean training keypoints and remains
learnable, and :math:`\\sigma_k = \\exp(\\texttt{prior\\_log\\_sigma}_k)`.

This module is intentionally single-head (interpretability constraint:
one attention map per part) and drops attention dropout for the same
reason.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartAttention(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        num_parts: int,
        d_attn: int = 384,
        use_spatial_prior: bool = False,
        mean_keypoints: Optional[torch.Tensor] = None,
        prior_sigma_init: float = 5.0,
    ) -> None:
        super().__init__()
        self.num_parts = num_parts
        self.d_attn = d_attn
        self.use_spatial_prior = use_spatial_prior

        self.part_queries = nn.Parameter(torch.randn(num_parts, feat_dim) * 0.02)
        self.W_q = nn.Linear(feat_dim, d_attn, bias=False)
        self.W_k = nn.Linear(feat_dim, d_attn, bias=False)
        self.W_v = nn.Linear(feat_dim, d_attn, bias=False)
        self.norm = nn.LayerNorm(d_attn)

        if use_spatial_prior:
            mu_init = (
                mean_keypoints.float().clone()
                if mean_keypoints is not None
                else torch.zeros(num_parts, 2)
            )
            self.prior_mu = nn.Parameter(mu_init)
            self.prior_log_sigma = nn.Parameter(
                torch.full((num_parts,), math.log(prior_sigma_init))
            )

    def forward(
        self,
        patch_features: torch.Tensor,
        gate: torch.Tensor,
        patch_coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            patch_features: ``[B, N, D]``
            gate:           ``[B, N]`` in ``[0, 1]``
            patch_coords:   ``[N, 2]`` (row, col) in patch units; required
                            when ``use_spatial_prior=True``

        Returns:
            part_tokens: ``[B, P, d_attn]``
            attn:        ``[B, P, N]`` post-softmax
            centroids:   ``[B, P, 2]`` or ``None``
        """
        if patch_features.ndim != 3:
            raise ValueError(patch_features.shape)
        B, N, D = patch_features.shape
        if gate.shape != (B, N):
            raise ValueError(f"gate {gate.shape} != expected ({B}, {N})")
        if self.use_spatial_prior and patch_coords is None:
            raise ValueError("patch_coords is required when use_spatial_prior=True")

        K = self.W_k(patch_features)
        V = self.W_v(patch_features)
        Q = self.W_q(self.part_queries).unsqueeze(0).expand(B, -1, -1)

        scores = torch.einsum("bpd,bnd->bpn", Q, K) / (self.d_attn ** 0.5)

        if self.use_spatial_prior:
            sigma = self.prior_log_sigma.exp()                       # [P]
            # diff: [P, N, 2] via broadcast [1,N,2] - [P,1,2]
            diff = patch_coords.unsqueeze(0) - self.prior_mu.unsqueeze(1)
            sq_dist = diff.pow(2).sum(dim=-1)                        # [P, N]
            log_gauss = (
                -0.5 * sq_dist / sigma.unsqueeze(-1).pow(2)
                - torch.log(sigma.unsqueeze(-1))
                - 0.5 * math.log(2 * math.pi)
            )                                                         # [P, N]
            scores = scores + log_gauss.unsqueeze(0)                 # [B, P, N]

        # Log-space gate injection. Use ``log(g + eps)`` to keep scores
        # finite even when gate == 0.
        scores = scores + torch.log(gate.unsqueeze(1) + 1e-6)
        attn = F.softmax(scores, dim=-1)

        part_tokens = self.norm(torch.einsum("bpn,bnd->bpd", attn, V))

        centroids: Optional[torch.Tensor] = None
        if patch_coords is not None:
            if patch_coords.shape != (N, 2):
                raise ValueError(
                    f"patch_coords {patch_coords.shape} != ({N}, 2)"
                )
            centroids = torch.einsum("bpn,nc->bpc", attn, patch_coords)

        return part_tokens, attn, centroids
