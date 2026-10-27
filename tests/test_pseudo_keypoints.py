"""Tests for pseudo-keypoint utilities."""

from __future__ import annotations

import torch

from pfcbm.data.pseudo_keypoints import (
    apply_prototype_permutation,
    assign_and_centroid,
    hungarian_prototype_to_part,
)


def test_assign_and_centroid_respects_patch_weights() -> None:
    patch_grid = 2
    features = torch.tensor(
        [
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )
    prototypes = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    weights = torch.tensor([[1.0, 0.2, 0.8, 0.5]], dtype=torch.float32)
    pseudo = assign_and_centroid(
        features, prototypes, patch_grid=patch_grid, weights=weights
    )
    assert pseudo.shape == (1, 2, 3)
    assert torch.allclose(pseudo[0, 0], torch.tensor([0.0, 1.0 / 6.0, 1.0]))
    assert torch.allclose(
        pseudo[0, 1], torch.tensor([1.0, 0.3846154, 1.0]), atol=1.0e-6
    )


def test_assign_and_centroid_matches_batched_execution() -> None:
    patch_grid = 2
    features = torch.tensor(
        [
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
            [[0.8, 0.2], [1.0, 0.0], [0.2, 0.8], [0.0, 1.0]],
        ],
        dtype=torch.float16,
    )
    prototypes = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    weights = torch.tensor(
        [[1.0, 0.8, 0.7, 0.9], [0.5, 1.0, 0.6, 0.4]], dtype=torch.float32
    )
    pseudo_full = assign_and_centroid(
        features, prototypes, patch_grid=patch_grid, weights=weights, batch_size=8
    )
    pseudo_batched = assign_and_centroid(
        features, prototypes, patch_grid=patch_grid, weights=weights, batch_size=1
    )
    assert torch.allclose(pseudo_full, pseudo_batched, atol=1.0e-6)


def test_hungarian_alignment_recovers_canonical_order() -> None:
    pseudo = torch.tensor(
        [
            [[9.0, 9.0, 1.0], [1.0, 1.0, 1.0], [5.0, 5.0, 1.0]],
            [[8.5, 9.5, 1.0], [0.5, 1.5, 1.0], [4.5, 4.5, 1.0]],
        ]
    )
    merged_gt = torch.tensor(
        [
            [[1.0, 1.0, 1.0], [5.0, 5.0, 1.0], [9.0, 9.0, 1.0]],
            [[0.5, 1.5, 1.0], [4.5, 4.5, 1.0], [8.5, 9.5, 1.0]],
        ]
    )
    permutation, _, _ = hungarian_prototype_to_part(pseudo, merged_gt)
    assert permutation.tolist() == [1, 2, 0]
    aligned = apply_prototype_permutation(pseudo, permutation)
    assert torch.allclose(aligned[..., :2], merged_gt[..., :2])
