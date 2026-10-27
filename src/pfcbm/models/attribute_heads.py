"""Part-routed attribute heads.

For every concept ``c`` we know its responsible body part (via the curated
``concept_part_map``). The head for concept ``c`` reads only from the
corresponding part token. Global attributes (e.g. ``has_size``) read from a
dedicated global token produced by :class:`GlobalTokenAttention` -- they do
*not* pool over part tokens.

This is the core of the PF-CBM factorization: concepts are not free to route
through whatever token best predicts the class.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn


class AttributeHeads(nn.Module):
    def __init__(
        self,
        d_attn: int,
        num_attributes: int,
        num_parts: int,
        concept_to_part: torch.Tensor,      # [C] long; -1 = global
        global_concept_mask: torch.Tensor,  # [C] bool; True = use global token
        num_global_tokens: int = 1,
        global_token_idx: Optional[torch.Tensor] = None,  # [C] long; -1 = part-routed
        temperature_clamp: Tuple[float, float] = (0.5, 5.0),
    ) -> None:
        super().__init__()
        if concept_to_part.shape != (num_attributes,):
            raise ValueError(concept_to_part.shape)
        if global_concept_mask.shape != (num_attributes,):
            raise ValueError(global_concept_mask.shape)

        num_global_concepts = int(global_concept_mask.sum().item())
        if num_global_concepts > 0 and num_global_tokens == 0:
            raise ValueError(
                f"{num_global_concepts} global concept(s) require num_global_tokens >= 1"
            )

        self.num_attributes = num_attributes
        self.num_parts = num_parts
        self.num_global_tokens = num_global_tokens
        self.d_attn = d_attn
        self.temp_lo, self.temp_hi = temperature_clamp

        self.weight = nn.Parameter(
            torch.randn(num_attributes, d_attn) * (d_attn ** -0.5)
        )
        self.bias = nn.Parameter(torch.zeros(num_attributes))
        self.log_temperature = nn.Parameter(torch.zeros(num_attributes))

        # Build global_token_idx: for each concept, which global token it maps to.
        # Part-routed concepts get -1 (unused).
        if global_token_idx is None:
            if num_global_tokens > 1 and num_global_concepts > 0:
                warnings.warn(
                    f"num_global_tokens={num_global_tokens} but global_token_idx is None: "
                    "all global concepts will route to token 0, leaving tokens 1+ unused. "
                    "Pass an explicit global_token_idx to distribute concepts across tokens.",
                    UserWarning,
                    stacklevel=2,
                )
            gti = torch.full((num_attributes,), -1, dtype=torch.long)
            gti[global_concept_mask.bool()] = 0
            global_token_idx = gti

        if global_token_idx.shape != (num_attributes,):
            raise ValueError(global_token_idx.shape)

        # Validate value ranges in the supplied (or auto-derived) index tensor.
        global_bool = global_concept_mask.bool()
        if num_global_concepts > 0:
            g_vals = global_token_idx[global_bool]
            if (g_vals < 0).any():
                raise ValueError(
                    "global_token_idx for global concepts must be >= 0; "
                    f"got min={int(g_vals.min())}"
                )
            if (g_vals >= num_global_tokens).any():
                raise ValueError(
                    f"global_token_idx values must be in [0, {num_global_tokens}); "
                    f"got max={int(g_vals.max())}"
                )
        if (~global_bool).any():
            part_vals = global_token_idx[~global_bool]
            if (part_vals != -1).any():
                raise ValueError(
                    "global_token_idx for part-routed concepts must be -1"
                )

        self.register_buffer("concept_to_part", concept_to_part.long())
        self.register_buffer("global_mask", global_concept_mask.bool())
        self.register_buffer("global_token_idx", global_token_idx.long())
        self.register_buffer(
            "global_idx",
            global_concept_mask.nonzero(as_tuple=False).squeeze(-1).long(),
        )
        self.register_buffer(
            "part_routed_idx",
            (~global_concept_mask.bool()).nonzero(as_tuple=False).squeeze(-1).long(),
        )

    def forward(
        self,
        part_tokens: torch.Tensor,
        global_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            part_tokens:    ``[B, P, d_attn]``
            global_tokens:  ``[B, G, d_attn]`` or ``None`` when no global concepts

        Returns:
            logits:       ``[B, C]``
            temperature:  ``[C]`` (clamped)
        """
        if part_tokens.ndim != 3:
            raise ValueError(part_tokens.shape)
        B, P, D = part_tokens.shape
        C = self.num_attributes
        if P != self.num_parts:
            raise ValueError(f"expected {self.num_parts} parts, got {P}")
        if D != self.d_attn:
            raise ValueError(f"expected d_attn {self.d_attn}, got {D}")
        if self.global_idx.numel() > 0 and global_tokens is None:
            raise ValueError("global_tokens required when global concepts are present")

        routed = part_tokens.new_zeros(B, C, D)

        # Part-routed concepts: gather by concept_to_part index.
        if self.part_routed_idx.numel() > 0:
            idx = self.concept_to_part[self.part_routed_idx]  # [C_part]
            routed[:, self.part_routed_idx] = part_tokens[:, idx, :]

        # Global concepts: hard-route to the assigned global token.
        if self.global_idx.numel() > 0:
            g_idx = self.global_token_idx[self.global_idx]   # [G_concepts]
            routed[:, self.global_idx] = global_tokens[:, g_idx, :]

        logits = (routed * self.weight.unsqueeze(0)).sum(-1) + self.bias  # [B, C]
        temperature = self.log_temperature.exp().clamp(self.temp_lo, self.temp_hi)
        return logits, temperature
