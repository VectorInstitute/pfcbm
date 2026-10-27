"""Tests for the PCA-based soft foreground prior."""

from __future__ import annotations

import torch

from pfcbm.training.pca_prior import PcaForegroundPrior, PcaPriorConfig


def _make_synthetic_features(
    num_images: int = 24, patch_grid: int = 4, feat_dim: int = 8
) -> torch.Tensor:
    torch.manual_seed(0)
    num_patches = patch_grid * patch_grid
    features = torch.randn(num_images, num_patches, feat_dim) * 0.2
    center_rows = slice(1, 3)
    center_cols = slice(1, 3)
    center_mask = torch.zeros((patch_grid, patch_grid), dtype=torch.bool)
    center_mask[center_rows, center_cols] = True
    center_mask = center_mask.reshape(-1)
    features[:, center_mask, 0] += 2.5
    features[:, ~center_mask, 0] -= 2.5
    return features.to(torch.float16)


def test_pca_prior_output_shape_and_range() -> None:
    features = _make_synthetic_features()
    prior = PcaForegroundPrior(
        patch_grid=4,
        cfg=PcaPriorConfig(
            max_fit_patches=200,
            fit_q=4,
            center_fraction=0.5,
            object_quantile=0.6,
            temperature=0.5,
            smooth_kernel=3,
            batch_size=8,
        ),
    ).fit(features)
    probs = prior.transform(features)
    assert probs.shape == (24, 16)
    assert torch.all(probs >= 0.0)
    assert torch.all(probs <= 1.0)


def test_pca_prior_prefers_center_object_region() -> None:
    features = _make_synthetic_features()
    prior = PcaForegroundPrior(
        patch_grid=4,
        cfg=PcaPriorConfig(
            max_fit_patches=200,
            fit_q=4,
            center_fraction=0.5,
            object_quantile=0.6,
            temperature=0.5,
            smooth_kernel=1,
            batch_size=8,
        ),
    ).fit(features)
    probs = prior.transform(features)
    center_mask = torch.zeros((4, 4), dtype=torch.bool)
    center_mask[1:3, 1:3] = True
    center_mask = center_mask.reshape(-1)
    center_mean = probs[:, center_mask].mean()
    border_mean = probs[:, ~center_mask].mean()
    assert center_mean > border_mean + 0.2


def test_selects_object_like_component_per_image() -> None:
    prior = PcaForegroundPrior(
        patch_grid=4,
        cfg=PcaPriorConfig(
            max_fit_patches=64,
            fit_q=4,
            center_fraction=0.5,
            object_quantile=0.6,
            temperature=0.5,
            smooth_kernel=1,
            batch_size=2,
        ),
    )
    center_mask = torch.zeros((4, 4), dtype=torch.bool)
    center_mask[1:3, 1:3] = True
    center_mask = center_mask.reshape(-1)
    border_mask = ~center_mask
    scores = torch.zeros((2, 3, 16), dtype=torch.float32)
    scores[0, 0, border_mask] = 2.0
    scores[0, 1, center_mask] = 3.0
    scores[1, 0, center_mask] = 2.5
    scores[1, 1, center_mask] = 0.3
    selected = prior._select_best_scores(scores)
    assert selected.shape == (2, 16)
    assert selected[0, center_mask].mean() > selected[0, border_mask].mean()
    assert selected[1, center_mask].mean() > selected[1, border_mask].mean()
