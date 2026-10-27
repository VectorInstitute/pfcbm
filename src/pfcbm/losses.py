"""PF-CBM training losses.

Four terms plus classification, combined with per-term weights. A term with
weight 0 is skipped entirely, so inputs it would need may be omitted.

* Concept: uncertainty-weighted BCE with per-concept temperature. Each
  ``(image, concept)`` term is weighted by CUB's certainty code
  ``(cert - 1) / 3`` clamped to ``[0, 1]``; certainty 0 (missing) is skipped.
* Foreground: BCE between gate logits and a patch-level target.
* Alignment: smooth-L1 between each part's attention centroid and its
  visible keypoint, both in patch units.
* Entropy: mean attention entropy, penalized to encourage sharp maps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyWeightedConceptLoss(nn.Module):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction != "mean":
            raise ValueError("only 'mean' reduction is implemented")

    def forward(
        self,
        logits: torch.Tensor,          # [B, C]
        temperature: torch.Tensor,      # [C]
        targets: torch.Tensor,          # [B, C] in {0, 1}
        certainty: torch.Tensor,        # [B, C] in {0, 1, 2, 3, 4}
    ) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(f"shape mismatch {logits.shape} vs {targets.shape}")
        if temperature.shape[0] != logits.shape[1]:
            raise ValueError("temperature must be [C]")
        if certainty.shape != targets.shape:
            raise ValueError("certainty shape must match targets")

        scaled = logits / temperature.unsqueeze(0)
        present = (certainty > 0).float()
        # (cert - 1) / 3 for cert in [1..4] gives [0, 1/3, 2/3, 1]. Clamp so
        # missing labels (cert == 0 after * present) contribute zero weight.
        u = ((certainty.float() - 1.0).clamp(min=0.0) / 3.0) * present

        per_elem = F.binary_cross_entropy_with_logits(
            scaled, targets.float(), reduction="none"
        )
        denom = u.sum().clamp(min=1.0)
        return (u * per_elem).sum() / denom


class ForegroundLoss(nn.Module):
    def forward(
        self, gate_logits: torch.Tensor, foreground_target: torch.Tensor
    ) -> torch.Tensor:
        if gate_logits.shape != foreground_target.shape:
            raise ValueError(
                f"gate {gate_logits.shape} vs target {foreground_target.shape}"
            )
        return F.binary_cross_entropy_with_logits(
            gate_logits, foreground_target.float()
        )


class CentroidAlignmentLoss(nn.Module):
    def __init__(self, sigma: float = 2.0) -> None:
        super().__init__()
        self.sigma = float(sigma)

    def forward(
        self,
        centroids: torch.Tensor,          # [B, P, 2] in patch units
        merged_keypoints: torch.Tensor,   # [B, P, 3] (row, col, visible) patch units
    ) -> torch.Tensor:
        if centroids.ndim != 3 or centroids.shape[-1] != 2:
            raise ValueError(centroids.shape)
        if merged_keypoints.shape[:-1] != centroids.shape[:-1]:
            raise ValueError(
                f"centroids {centroids.shape} vs kp {merged_keypoints.shape}"
            )

        visible = merged_keypoints[..., 2] > 0.5                 # [B, P] bool
        kp = merged_keypoints[..., :2].to(centroids.dtype)       # [B, P, 2]

        diff = centroids - kp                                     # [B, P, 2]
        per_elem = F.smooth_l1_loss(
            diff, torch.zeros_like(diff), beta=self.sigma, reduction="none"
        )
        per_part = per_elem.sum(dim=-1)                           # [B, P]
        per_part = per_part * visible.float()

        denom = visible.float().sum().clamp(min=1.0)
        return per_part.sum() / denom


class EntropyRegularizer(nn.Module):
    def forward(self, attn: torch.Tensor) -> torch.Tensor:
        if attn.ndim != 3:
            raise ValueError(attn.shape)
        eps = 1e-8
        entropy = -(attn * (attn + eps).log()).sum(dim=-1)  # [B, P]
        return entropy.mean()


@dataclass
class LossWeights:
    cls: float = 0.0          # classification (CE)
    concept: float = 1.0      # uncertainty-weighted BCE
    fg: float = 0.5           # foreground gate BCE
    alignment: float = 0.5    # centroid regression
    entropy: float = 0.01     # attention entropy (penalty on high entropy)


class CombinedLoss(nn.Module):
    """Weighted sum of the four PF-CBM terms and classification."""

    def __init__(
        self,
        weights: LossWeights,
        align_sigma: float = 2.0,
    ) -> None:
        super().__init__()
        self.weights = weights
        self.concept_loss = UncertaintyWeightedConceptLoss()
        self.alignment_loss = CentroidAlignmentLoss(sigma=align_sigma)
        self.fg_loss = ForegroundLoss()
        self.entropy = EntropyRegularizer()

    def forward(
        self,
        *,
        class_logits: torch.Tensor,            # [B, num_classes]
        class_targets: torch.Tensor,            # [B]
        concept_logits: torch.Tensor,           # [B, C]
        temperature: torch.Tensor,              # [C]
        concept_targets: torch.Tensor,          # [B, C]
        concept_certainty: torch.Tensor,        # [B, C]
        gate_logits: Optional[torch.Tensor] = None,    # [B, N]
        foreground_target: Optional[torch.Tensor] = None,  # [B, N]
        centroids: Optional[torch.Tensor] = None,       # [B, P, 2]
        merged_keypoints: Optional[torch.Tensor] = None,  # [B, P, 3]
        attn: Optional[torch.Tensor] = None,             # [B, P, N]
        global_attn: Optional[torch.Tensor] = None,     # [B, G, N]
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        w = self.weights

        # Classification (Stage 2 only; Stage 1 passes cls=0)
        if w.cls > 0:
            cls = F.cross_entropy(class_logits, class_targets)
        else:
            cls = class_logits.new_zeros(())

        concept = self.concept_loss(
            concept_logits, temperature, concept_targets, concept_certainty
        )

        fg = class_logits.new_zeros(())
        if w.fg > 0 and gate_logits is not None and foreground_target is not None:
            fg = self.fg_loss(gate_logits, foreground_target)

        align = class_logits.new_zeros(())
        if (
            w.alignment > 0
            and centroids is not None
            and merged_keypoints is not None
        ):
            align = self.alignment_loss(centroids, merged_keypoints)

        ent = class_logits.new_zeros(())
        if w.entropy > 0:
            ent_terms = []
            if attn is not None:
                ent_terms.append(self.entropy(attn))
            if global_attn is not None:
                ent_terms.append(self.entropy(global_attn))
            if ent_terms:
                ent = sum(ent_terms) / len(ent_terms)

        total = (
            w.cls * cls
            + w.concept * concept
            + w.fg * fg
            + w.alignment * align
            + w.entropy * ent
        )

        report = {
            "loss": float(total.detach().cpu()),
            "cls": float(cls.detach().cpu()),
            "concept": float(concept.detach().cpu()),
            "fg": float(fg.detach().cpu()),
            "alignment": float(align.detach().cpu()),
            "entropy": float(ent.detach().cpu()),
        }
        return total, report
