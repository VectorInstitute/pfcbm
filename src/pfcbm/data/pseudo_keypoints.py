"""Pseudo-keypoints from cached patch features.

This module builds weak part-localization targets without ground-truth part
keypoints. The intended fast path is:

1. Build a soft foreground prior (e.g. PCA prior) over patches.
2. Fit a shared prototype bank on train-split bird patches.
3. Hard-assign patches to prototypes and convert each prototype assignment into
   an attention-style centroid in patch coordinates.

The resulting tensor has the same ``[N, P, 3]`` shape as merged CUB keypoints
and can therefore be consumed by :class:`pfcbm.losses.CentroidAlignmentLoss`
without changing the loss implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans


@dataclass
class PseudoKeypointConfig:
    max_fit_patches: int = 200_000
    random_seed: int = 0
    num_init: int = 5
    kmeans_batch_size: int = 4096
    assign_batch_size: int = 32
    min_patch_weight: float = 1.0e-3
    eps: float = 1.0e-6


def _sample_patch_bank(
    features: torch.Tensor,
    weights: torch.Tensor | None,
    cfg: PseudoKeypointConfig,
) -> torch.Tensor:
    """Sample a weighted patch bank for prototype fitting."""
    if features.ndim != 3:
        raise ValueError(f"expected [N, Np, D] features, got {tuple(features.shape)}")
    num_images, num_patches, _ = features.shape
    total_patches = num_images * num_patches
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(cfg.random_seed))
    if weights is None:
        num_samples = min(int(cfg.max_fit_patches), total_patches)
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        flat_idx = torch.randperm(total_patches, generator=generator)[:num_samples]
    else:
        if weights.shape != features.shape[:2]:
            raise ValueError(
                f"weights {tuple(weights.shape)} vs features {tuple(features.shape[:2])}"
            )
        probs = weights.reshape(-1).float().clamp_min(0.0)
        keep = probs > cfg.min_patch_weight
        if not torch.any(keep):
            raise ValueError("no patches survived pseudo-keypoint weighting")
        valid_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
        num_samples = min(int(cfg.max_fit_patches), int(valid_idx.numel()))
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if num_samples < valid_idx.numel():
            sample_probs = probs[valid_idx]
            sample_probs = sample_probs / sample_probs.sum().clamp_min(cfg.eps)
            sample_offsets = torch.multinomial(
                sample_probs,
                num_samples=num_samples,
                replacement=False,
                generator=generator,
            )
            flat_idx = valid_idx[sample_offsets]
        else:
            flat_idx = valid_idx
    image_idx = torch.div(flat_idx, num_patches, rounding_mode="floor")
    patch_idx = flat_idx.remainder(num_patches)
    sample = features[image_idx, patch_idx].float()
    return F.normalize(sample, dim=-1, eps=cfg.eps)


def fit_global_prototypes(
    features: torch.Tensor,
    num_parts: int,
    cfg: PseudoKeypointConfig,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fit a shared cosine-style prototype bank from cached patch features."""
    if num_parts <= 0:
        raise ValueError(f"num_parts must be positive, got {num_parts}")
    sample = _sample_patch_bank(features, weights, cfg)
    kmeans = MiniBatchKMeans(
        n_clusters=num_parts,
        batch_size=int(cfg.kmeans_batch_size),
        n_init=int(cfg.num_init),
        random_state=int(cfg.random_seed),
    )
    kmeans.fit(sample.cpu().numpy())
    centers = torch.from_numpy(kmeans.cluster_centers_).float()
    return F.normalize(centers, dim=-1, eps=cfg.eps)


def _patch_coords(patch_grid: int, device: torch.device) -> torch.Tensor:
    rows = torch.arange(patch_grid, device=device, dtype=torch.float32)
    cols = torch.arange(patch_grid, device=device, dtype=torch.float32)
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack([grid_r.reshape(-1), grid_c.reshape(-1)], dim=-1)


def assign_and_centroid(
    features: torch.Tensor,
    prototypes: torch.Tensor,
    patch_grid: int,
    weights: torch.Tensor | None = None,
    eps: float = 1.0e-6,
    batch_size: int = 32,
) -> torch.Tensor:
    """Assign patches to prototypes and convert assignments into centroids."""
    if features.ndim != 3:
        raise ValueError(f"expected [N, Np, D] features, got {tuple(features.shape)}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    num_images, num_patches, _ = features.shape
    num_parts = prototypes.shape[0]
    if patch_grid * patch_grid != num_patches:
        raise ValueError(
            f"patch_grid {patch_grid} is incompatible with {num_patches} patches"
        )
    protos = F.normalize(prototypes.float(), dim=-1, eps=eps)
    coords = _patch_coords(patch_grid, features.device)
    if weights is not None and weights.shape != features.shape[:2]:
        raise ValueError(
            f"weights {tuple(weights.shape)} vs features {tuple(features.shape[:2])}"
        )
    outputs: list[torch.Tensor] = []
    for start in range(0, num_images, batch_size):
        end = min(start + batch_size, num_images)
        feats = F.normalize(features[start:end].float(), dim=-1, eps=eps)
        sims = torch.einsum("bnd,pd->bnp", feats, protos)
        assignment = torch.argmax(sims, dim=-1)
        one_hot = F.one_hot(assignment, num_classes=num_parts).to(torch.float32)
        if weights is None:
            patch_weights = torch.ones(
                (end - start, num_patches),
                dtype=torch.float32,
                device=features.device,
            )
        else:
            patch_weights = weights[start:end].to(
                features.device, dtype=torch.float32
            ).clamp_min(0.0)
        weighted_assign = one_hot * patch_weights.unsqueeze(-1)
        numer = torch.einsum("bnp,nc->bpc", weighted_assign, coords)
        denom = weighted_assign.sum(dim=1)
        centroids = numer / denom.unsqueeze(-1).clamp_min(eps)
        visible = (denom > eps).to(torch.float32)
        outputs.append(torch.cat([centroids, visible.unsqueeze(-1)], dim=-1).cpu())
    return torch.cat(outputs, dim=0)


def hungarian_prototype_to_part(
    pseudo_keypoints: torch.Tensor,
    merged_keypoints: torch.Tensor,
    missing_cost: float = 1.0e6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match prototype indices to canonical part indices using Hungarian."""
    if pseudo_keypoints.ndim != 3 or merged_keypoints.ndim != 3:
        raise ValueError("expected [N, P, 3] pseudo and gt keypoint tensors")
    if pseudo_keypoints.shape[-1] != 3 or merged_keypoints.shape[-1] != 3:
        raise ValueError("keypoints must store (row, col, visible)")
    pseudo_vis = pseudo_keypoints[..., 2] > 0.5
    gt_vis = merged_keypoints[..., 2] > 0.5
    joint_vis = pseudo_vis[:, :, None] & gt_vis[:, None, :]
    dist = torch.norm(
        pseudo_keypoints[:, :, None, :2] - merged_keypoints[:, None, :, :2], dim=-1
    )
    weight = joint_vis.to(dist.dtype)
    count = weight.sum(dim=0)
    summed = (dist * weight).sum(dim=0)
    mean_dist = summed / count.clamp_min(1.0)
    cost = mean_dist.clone()
    cost[count == 0] = float(missing_cost)
    row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())
    permutation = torch.empty(len(col_ind), dtype=torch.long)
    permutation[torch.from_numpy(col_ind)] = torch.from_numpy(row_ind).long()
    return permutation, mean_dist.cpu(), count.cpu()


def apply_prototype_permutation(
    pseudo_keypoints: torch.Tensor,
    permutation: torch.Tensor,
) -> torch.Tensor:
    """Reorder a ``[N, P, 3]`` pseudo-keypoint tensor into canonical part order."""
    if pseudo_keypoints.ndim != 3 or pseudo_keypoints.shape[-1] != 3:
        raise ValueError(f"expected [N, P, 3], got {tuple(pseudo_keypoints.shape)}")
    return pseudo_keypoints[:, permutation, :]


def permute_prototypes(prototypes: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Reorder prototype vectors with the same permutation used for centroids."""
    if prototypes.ndim != 2:
        raise ValueError(f"expected [P, D], got {tuple(prototypes.shape)}")
    return prototypes[permutation]
