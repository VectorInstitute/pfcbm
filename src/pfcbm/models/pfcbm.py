"""PF-CBM top-level model.

Composes :class:`SoftForegroundGate`, :class:`PartAttention`,
:class:`GlobalTokenAttention`, :class:`AttributeHeads`, and a linear class
predictor. Forward returns a dictionary of intermediates: callers (trainer,
evaluator, viz) pick what they need without the model knowing about losses.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from pfcbm.models.attribute_heads import AttributeHeads
from pfcbm.models.fg_gate import SoftForegroundGate
from pfcbm.models.global_attention import GlobalTokenAttention
from pfcbm.models.part_attention import PartAttention


def _patch_coords(patch_grid: int) -> torch.Tensor:
    ri = torch.arange(patch_grid).float()
    grid_r, grid_c = torch.meshgrid(ri, ri, indexing="ij")
    return torch.stack([grid_r, grid_c], dim=-1).reshape(-1, 2)


class PFCBM(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        num_attributes: int,
        num_classes: int,
        num_parts: int,
        concept_to_part: torch.Tensor,
        global_concept_mask: torch.Tensor,
        d_attn: int = 384,
        gate_hidden: int = 256,
        patch_grid: int = 32,
        spatial_prior: bool = False,
        mean_keypoints: Optional[torch.Tensor] = None,
        prior_sigma_init: float = 5.0,
        concept_dropout: float = 0.1,
        num_global_tokens: int = 1,
        global_token_idx: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_attributes = num_attributes
        self.num_classes = num_classes
        self.num_parts = num_parts
        self.patch_grid = patch_grid

        self.gate = SoftForegroundGate(feat_dim, gate_hidden)
        self.part_attn = PartAttention(
            feat_dim, num_parts, d_attn,
            use_spatial_prior=spatial_prior,
            mean_keypoints=mean_keypoints,
            prior_sigma_init=prior_sigma_init,
        )
        self.global_attn = GlobalTokenAttention(feat_dim, num_global_tokens, d_attn)
        self.heads = AttributeHeads(
            d_attn, num_attributes, num_parts, concept_to_part, global_concept_mask,
            num_global_tokens=num_global_tokens,
            global_token_idx=global_token_idx,
        )

        self.classifier = nn.Linear(num_attributes, num_classes)

        self.dropout = nn.Dropout(p=concept_dropout)
        self.register_buffer("patch_coords", _patch_coords(patch_grid))

    def forward(self, patch_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        gate, gate_logits = self.gate(patch_features)
        part_tokens, attn, centroids = self.part_attn(
            patch_features, gate, self.patch_coords
        )
        global_tokens, global_attn = self.global_attn(patch_features, gate)
        concept_logits, temperature = self.heads(part_tokens, global_tokens)
        concept_probs = torch.sigmoid(concept_logits / temperature)

        class_logits = self.classifier(self.dropout(concept_probs))

        return {
            "gate": gate,
            "gate_logits": gate_logits,
            "part_tokens": part_tokens,
            "attn": attn,
            "centroids": centroids,
            "global_tokens": global_tokens,
            "global_attn": global_attn,
            "concept_logits": concept_logits,
            "concept_probs": concept_probs,
            "temperature": temperature,
            "class_logits": class_logits,
        }

    # ------------------------------------------------------------------
    # Helpers for the two-stage trainer
    # ------------------------------------------------------------------
    def stage1_parameters(self):
        """Everything except the classifier and temperature (Stage 1)."""
        mods = [self.gate, self.part_attn, self.global_attn, self.heads]
        for m in mods:
            for n, p in m.named_parameters():
                if "log_temperature" in n:
                    continue
                yield p

    def stage2_backbone_path(self):
        """Gate + part/global attention + heads minus temperature (lower LR in Stage 2)."""
        for m in (self.gate, self.part_attn, self.global_attn):
            for p in m.parameters():
                yield p
        for n, p in self.heads.named_parameters():
            if "log_temperature" in n:
                continue
            yield p

    def stage2_classifier_path(self):
        """Classifier + per-concept temperatures (full LR in Stage 2)."""
        for p in self.classifier.parameters():
            yield p
        yield self.heads.log_temperature
