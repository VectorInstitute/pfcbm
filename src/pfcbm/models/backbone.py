"""Frozen DINOv3 backbone wrapper (HuggingFace ``transformers``).

We load DINOv3 ViT checkpoints from the HuggingFace Hub via
``transformers.AutoModel.from_pretrained(...)``. The model IDs live under
the ``facebook`` org, e.g. ``facebook/dinov3-vitb16-pretrain-lvd1689m``.

DINOv3 ViT checkpoints ship **gated** on the Hub — accept the license on
the model page and (for the first run) authenticate via ``huggingface-cli
login`` so ``from_pretrained`` can fetch the weights.

The HuggingFace DINOv3 forward returns ``last_hidden_state`` of shape
``[B, 1 + num_register + num_patches, D]`` (CLS + register tokens +
patch tokens, in that order). ``DinoV3FeatureExtractor`` strips the
first ``1 + num_register`` entries and returns patch tokens only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


# Canonical handle we use in configs / cache keys.
DEFAULT_DINOV3 = "facebook/dinov3-vitb16-pretrain-lvd1689m"

# ImageNet normalization stats used by DINOv3.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class BackboneSpec:
    name: str
    feat_dim: int
    patch_size: int
    num_register_tokens: int   # "storage tokens" in the reference repo


_KNOWN_BACKBONES: dict[str, BackboneSpec] = {
    "facebook/dinov3-vits16-pretrain-lvd1689m": BackboneSpec(
        name="facebook/dinov3-vits16-pretrain-lvd1689m",
        feat_dim=384, patch_size=16, num_register_tokens=4,
    ),
    "facebook/dinov3-vitb16-pretrain-lvd1689m": BackboneSpec(
        name="facebook/dinov3-vitb16-pretrain-lvd1689m",
        feat_dim=768, patch_size=16, num_register_tokens=4,
    ),
    "facebook/dinov3-vitl16-pretrain-lvd1689m": BackboneSpec(
        name="facebook/dinov3-vitl16-pretrain-lvd1689m",
        feat_dim=1024, patch_size=16, num_register_tokens=4,
    ),
}


def get_spec(name: str) -> BackboneSpec:
    if name not in _KNOWN_BACKBONES:
        raise KeyError(
            f"unknown backbone {name!r}. Known: {list(_KNOWN_BACKBONES)}"
        )
    return _KNOWN_BACKBONES[name]


def load_dinov3(
    name: str = DEFAULT_DINOV3,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[nn.Module, BackboneSpec]:
    """Load a frozen DINOv3 backbone from HuggingFace.

    Args:
        name: HF model id, e.g. ``facebook/dinov3-vitb16-pretrain-lvd1689m``.
        revision: HF commit hash to pin the exact weights.
        cache_dir: optional HF cache directory override.
    """
    try:
        from transformers import AutoModel
    except ImportError as e:  # pragma: no cover - dependency guard
        raise ImportError(
            "The `transformers` package is required to load DINOv3. "
            "Install with `pip install transformers`."
        ) from e

    try:
        model = AutoModel.from_pretrained(name, revision=revision, cache_dir=cache_dir)
    except Exception as exc:  # noqa: BLE001 — surface a user-actionable message
        raise RuntimeError(
            f"Failed to load DINOv3 weights for {name!r}.\n"
            "DINOv3 models are gated on HuggingFace. Accept the license at\n"
            f"  https://huggingface.co/{name}\n"
            "and run `huggingface-cli login` to authenticate. See\n"
            "https://huggingface.co/docs/transformers/model_doc/dinov3 "
            "for details."
        ) from exc

    spec = get_spec(name)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, spec


class DinoV3FeatureExtractor(nn.Module):
    """Forward images through DINOv3 and return patch tokens only.

    ``forward`` accepts ``[B, 3, H, W]`` (ImageNet-normalized) and returns
    ``[B, N_patches, D]`` where ``N_patches = (H/patch) * (W/patch)``.
    CLS and register tokens are discarded.
    """

    def __init__(self, model: nn.Module, spec: BackboneSpec) -> None:
        super().__init__()
        self.model = model
        self.spec = spec
        # CLS + register tokens at the front of last_hidden_state.
        self._num_prefix = 1 + spec.num_register_tokens

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=images)
        tokens = out.last_hidden_state  # [B, 1 + R + N, D]
        return tokens[:, self._num_prefix :, :]


def normalize_image(t: torch.Tensor) -> torch.Tensor:
    """Apply ImageNet normalization to a ``[*, 3, H, W]`` tensor in ``[0, 1]``."""
    mean = torch.tensor(IMAGENET_MEAN, device=t.device, dtype=t.dtype).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=t.device, dtype=t.dtype).view(-1, 1, 1)
    return (t - mean) / std
