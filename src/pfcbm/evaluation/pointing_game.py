"""Pointing game: how well attention localizes the annotated keypoint.

Two variants:

* **Argmax accuracy**: the patch with highest attention is within
  ``tolerance`` Manhattan patches of the ground-truth keypoint.
* **Continuous centroid distance**: L2 distance, in patch units, between
  the attention-weighted centroid and the keypoint. Captures graceful
  degradation that the argmax-only metric misses.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


def argmax_pointing(
    attn: torch.Tensor,               # [B, P, N] or [B, C, N]
    keypoints: torch.Tensor,          # [B, P, 3] (row, col, visible) in patch units
    tolerance: int = 1,
    patch_grid: Optional[int] = None,
) -> float:
    if attn.ndim != 3 or keypoints.ndim != 3 or keypoints.shape[-1] != 3:
        raise ValueError(f"{attn.shape}, {keypoints.shape}")
    B, P, N = attn.shape
    if P != keypoints.shape[1]:
        raise ValueError("P mismatch")
    H = W = patch_grid or int(round(N ** 0.5))
    if H * W != N:
        raise ValueError("N is not a perfect square; pass patch_grid explicitly")

    flat = attn.reshape(B, P, -1)
    argmax = flat.argmax(dim=-1)  # [B, P]
    pred_row = argmax // W
    pred_col = argmax % W

    # Keypoints are float patch coordinates (patch i's center is exactly i,
    # see pfcbm/data/cache.py:keypoint_to_patch_space), so the nearest patch
    # index is round(), not a floor-truncating .long() cast.
    kp_row = keypoints[..., 0].round().long()
    kp_col = keypoints[..., 1].round().long()
    visible = keypoints[..., 2] > 0.5

    dist = (pred_row - kp_row).abs() + (pred_col - kp_col).abs()  # [B, P]
    hit = (dist <= tolerance) & visible
    total = visible.sum().clamp(min=1).item()
    return float(hit.sum().item()) / total


def centroid_distance(
    centroids: torch.Tensor,          # [B, P, 2]
    keypoints: torch.Tensor,          # [B, P, 3]
) -> Tuple[float, np.ndarray]:
    """Return (mean_distance, per_part_mean_distance[P])."""
    if centroids.shape[:-1] != keypoints.shape[:-1]:
        raise ValueError(f"{centroids.shape} vs {keypoints.shape}")
    kp = keypoints[..., :2]
    visible = keypoints[..., 2] > 0.5

    diff = centroids - kp
    dist = diff.norm(dim=-1)  # [B, P]
    dist = dist * visible.float()

    per_part = np.zeros(centroids.shape[1], dtype=np.float32)
    for p in range(centroids.shape[1]):
        mask = visible[:, p]
        if mask.sum() == 0:
            per_part[p] = float("nan")
        else:
            per_part[p] = float(
                dist[mask.to(torch.bool), p].mean().item()
            ) if mask.sum() > 0 else float("nan")

    denom = visible.sum().clamp(min=1).item()
    mean = float(dist.sum().item()) / denom
    return mean, per_part
