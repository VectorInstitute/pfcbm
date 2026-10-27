"""Feature extraction + caching for PF-CBM.

One cache per ``(dataset, backbone, resolution, bbox_crop)``. Lives as a
directory with a raw feature memmap, small ``.pt`` tensors, and a
``meta.json`` side-car. Training and evaluation only touch the cache.

File layout::

    cache/<cache_key>/
        train_patch_features.npy     # [N, Np, D] fp16 raw memmap
        train_bbox_masks.pt          # [N, Np]    bool
        train_concept_labels.pt      # [N, C]     int8
        train_concept_certainty.pt   # [N, C]     int8
        train_class_labels.pt        # [N]        int64
        train_keypoints.pt           # [N, 15, 3] fp32  (row, col, visible)
        train_image_ids.pt           # [N]        int64
        val_*.pt / test_*.pt
        meta.json

Keypoints are stored in *patch* space (row, col), not pixels, so they're
directly comparable with PartAttention's centroid outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from pfcbm.data.base import ConceptDataset


SPLITS = ("train", "val", "test")


@dataclass
class CacheMeta:
    backbone: str
    resolution: int
    patch_size: int
    num_patches: int  # (resolution // patch_size) ** 2
    feat_dim: int
    bbox_crop: bool
    pad: float
    num_concepts: int
    num_classes: int
    dataset_name: str
    revision: Optional[str] = None  # HF commit of the backbone weights


def cache_key(
    backbone: str, resolution: int, bbox_crop: bool, dataset_name: str
) -> str:
    """Deterministic cache key: ``<dataset>_<backbone-slug>_<res>_<crop>``."""
    slug = backbone.replace("/", "-").replace(".", "_")
    crop = "bbox" if bbox_crop else "full"
    return f"{dataset_name}_{slug}_{resolution}_{crop}"


def cache_dir(root: str, key: str) -> str:
    return os.path.join(root, key)


def pseudo_keypoints_path(directory: str, split: str, tag: str) -> str:
    """Pseudo-keypoints are tagged so variants built from different foreground
    priors on the same cache never overwrite each other."""
    return os.path.join(directory, f"{split}_pseudo_keypoints_{tag}.pt")


def save_meta(directory: str, meta: CacheMeta) -> None:
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "meta.json"), "w") as f:
        json.dump(asdict(meta), f, indent=2)


def load_meta(directory: str) -> CacheMeta:
    with open(os.path.join(directory, "meta.json")) as f:
        return CacheMeta(**json.load(f))


# ------------------------------------------------------------------
# Keypoint transform (pixel -> patch)
# ------------------------------------------------------------------
def _crop_box(
    bbox: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    pad: float,
    bbox_crop: bool,
) -> Tuple[float, float, float, float]:
    if not bbox_crop:
        return (0.0, 0.0, float(img_w), float(img_h))
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    x1 = max(0.0, x1 - w * pad)
    y1 = max(0.0, y1 - h * pad)
    x2 = min(float(img_w), x2 + w * pad)
    y2 = min(float(img_h), y2 + h * pad)
    return (x1, y1, x2, y2)


def keypoint_to_patch_space(
    raw_kp: np.ndarray,
    bbox: Tuple[float, float, float, float],
    img_size: Tuple[int, int],
    resolution: int,
    patch_size: int,
    bbox_crop: bool,
    pad: float,
) -> np.ndarray:
    """Transform CUB ``(x, y, visible)`` pixel keypoints to ``(row, col, visible)``
    in float patch units.

    Patch ``i`` (the i-th ViT/DINO patch token, covering normalized crop
    range ``[i/n_patch, (i+1)/n_patch)``) is centered at coordinate ``i`` in
    this space, matching both the model's ``patch_coords`` reference grid
    (``torch.arange(n_patch)``, see ``pfcbm/models/pfcbm.py:_patch_coords``)
    and :func:`bbox_patch_mask`'s patch-center convention below. Sub-patch
    position is preserved as a float rather than rounded to the nearest
    patch index, so two landmarks inside the same patch are no longer
    indistinguishable. Previously this used ``round(u * (n_patch - 1))``,
    an endpoint-anchored integer quantization that both discarded sub-patch
    precision and disagreed with :func:`bbox_patch_mask`'s patch-center
    definition, most visibly near the image edges."""
    img_w, img_h = img_size
    x1, y1, x2, y2 = _crop_box(bbox, img_w, img_h, pad, bbox_crop)
    crop_w = max(1e-6, x2 - x1)
    crop_h = max(1e-6, y2 - y1)
    n_patch = resolution // patch_size

    out = np.zeros_like(raw_kp)
    for p in range(raw_kp.shape[0]):
        px, py, vis = raw_kp[p]
        if vis < 0.5:
            out[p] = [0.0, 0.0, 0.0]
            continue
        # Out of crop => mark invisible
        if px < x1 or px > x2 or py < y1 or py > y2:
            out[p] = [0.0, 0.0, 0.0]
            continue
        u = (px - x1) / crop_w  # normalized [0, 1]
        v = (py - y1) / crop_h
        patch_col = float(np.clip(u * n_patch - 0.5, 0.0, n_patch - 1))
        patch_row = float(np.clip(v * n_patch - 0.5, 0.0, n_patch - 1))
        out[p] = [patch_row, patch_col, 1.0]
    return out


def bbox_patch_mask(
    bbox: Tuple[float, float, float, float],
    img_size: Tuple[int, int],
    resolution: int,
    patch_size: int,
    bbox_crop: bool,
    pad: float,
) -> np.ndarray:
    """Return a ``[Np]`` bool mask: True where a patch *center* lies inside the
    bbox (in crop coordinates)."""
    img_w, img_h = img_size
    x1, y1, x2, y2 = _crop_box(bbox, img_w, img_h, pad, bbox_crop)
    crop_w = max(1e-6, x2 - x1)
    crop_h = max(1e-6, y2 - y1)
    n_patch = resolution // patch_size

    # Patch centers in crop space (pixels)
    px = (np.arange(n_patch) + 0.5) * (crop_w / n_patch)
    py = (np.arange(n_patch) + 0.5) * (crop_h / n_patch)

    # In crop frame, bbox always fills the image (bbox_crop=True case) or
    # the original bbox inside the full image (bbox_crop=False).
    if bbox_crop:
        # After cropping with padding, the bbox-in-crop is:
        bx1 = bbox[0] - x1
        by1 = bbox[1] - y1
        bx2 = bbox[2] - x1
        by2 = bbox[3] - y1
    else:
        bx1, by1, bx2, by2 = bbox

    grid_x = px[None, :]  # [1, n]
    grid_y = py[:, None]  # [n, 1]
    inside = (grid_x >= bx1) & (grid_x <= bx2) & (grid_y >= by1) & (grid_y <= by2)
    return inside.reshape(-1).astype(bool)


# ------------------------------------------------------------------
# In-memory cache loader (used by training code)
# ------------------------------------------------------------------
@dataclass
class SplitCache:
    features: torch.Tensor       # [N, Np, D] fp16
    bbox_masks: torch.Tensor     # [N, Np] bool
    concept_labels: torch.Tensor # [N, C] int8
    concept_certainty: torch.Tensor  # [N, C] int8
    class_labels: torch.Tensor   # [N] int64
    keypoints: torch.Tensor      # [N, 15, 3] fp32 (row, col, visible) patch units
    image_ids: torch.Tensor      # [N] int64
    pseudo_keypoints: Optional[torch.Tensor] = None  # [N, P, 3] fp32 when present
    meta: CacheMeta = field(default_factory=lambda: None)


def load_split(
    directory: str,
    split: str,
    concept_indices: Optional[list] = None,
    pseudo_keypoints_tag: Optional[str] = None,
) -> SplitCache:
    """Load a cached split from *directory*.

    Args:
        directory: cache directory produced by ``extract_features.py``.
        split: one of ``"train"``, ``"val"``, ``"test"``.
        concept_indices: optional list of 0-based column indices into the
            full concept tensor (e.g. the CBM-112 subset).  When provided,
            ``concept_labels`` and ``concept_certainty`` are sliced to these
            columns so the returned ``SplitCache`` has shape ``[N, len(indices)]``.
        pseudo_keypoints_tag: when given, also load
            ``{split}_pseudo_keypoints_{tag}.pt`` written by
            ``build_pseudo_keypoints.py``.

    Features are memory-mapped from ``{split}_patch_features.npy``.
    """
    if split not in SPLITS:
        raise ValueError(split)

    tensors: Dict[str, torch.Tensor] = {}

    meta = load_meta(directory)
    feat_npy = os.path.join(directory, f"{split}_patch_features.npy")
    if not os.path.exists(feat_npy):
        raise FileNotFoundError(feat_npy)
    # The extractor writes a raw np.memmap (no numpy header), so N is
    # inferred from the file size.
    item_bytes = meta.num_patches * meta.feat_dim * np.dtype(np.float16).itemsize
    file_bytes = os.path.getsize(feat_npy)
    if file_bytes % item_bytes != 0:
        raise ValueError(
            f"{feat_npy} size {file_bytes} is not a multiple of per-sample size "
            f"{item_bytes} bytes; looks truncated (interrupted extraction)."
        )
    n = file_bytes // item_bytes
    arr = np.memmap(feat_npy, dtype=np.float16, mode="r",
                    shape=(n, meta.num_patches, meta.feat_dim))
    # The extractor pre-allocates the memmap at full size before filling it in
    # sample order, so an interrupted extraction leaves a correctly sized file
    # with a zero-filled tail. A real DINOv3 feature is never all-zero.
    if n > 0 and not np.any(arr[-1]):
        raise ValueError(
            f"{feat_npy}: last sample is all-zero, so extraction was likely "
            "interrupted. Re-run extract_features.py for this split."
        )
    tensors["features"] = torch.from_numpy(arr)

    pt_files = {
        "bbox_masks":        f"{split}_bbox_masks.pt",
        "concept_labels":    f"{split}_concept_labels.pt",
        "concept_certainty": f"{split}_concept_certainty.pt",
        "class_labels":      f"{split}_class_labels.pt",
        "keypoints":         f"{split}_keypoints.pt",
        "image_ids":         f"{split}_image_ids.pt",
    }
    for k, name in pt_files.items():
        path = os.path.join(directory, name)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        tensors[k] = torch.load(path, map_location="cpu", weights_only=True)

    if concept_indices is not None:
        idx = torch.tensor(concept_indices, dtype=torch.long)
        tensors["concept_labels"] = tensors["concept_labels"][:, idx]
        tensors["concept_certainty"] = tensors["concept_certainty"][:, idx]

    pseudo_keypoints = None
    if pseudo_keypoints_tag is not None:
        path = pseudo_keypoints_path(directory, split, pseudo_keypoints_tag)
        if os.path.exists(path):
            pseudo_keypoints = torch.load(path, map_location="cpu", weights_only=True)
    return SplitCache(meta=meta, pseudo_keypoints=pseudo_keypoints, **tensors)
