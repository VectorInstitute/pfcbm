"""Tests for bilateral keypoint merge."""

from __future__ import annotations

import torch

from pfcbm.data.symmetric_kp import (
    MERGED_PART_NAMES,
    NUM_MERGED_PARTS,
    RAW_PART_NAMES,
    merge_symmetric_keypoints,
)


def _make_raw_kp() -> torch.Tensor:
    """Return a ``[1, 15, 3]`` with zero positions and invisible flags."""
    return torch.zeros(1, 15, 3)


def test_output_shape() -> None:
    kp = _make_raw_kp()
    merged = merge_symmetric_keypoints(kp)
    assert merged.shape == (1, NUM_MERGED_PARTS, 3)
    assert NUM_MERGED_PARTS == 12


def test_both_visible_centroid() -> None:
    kp = _make_raw_kp()
    # left_eye, right_eye = (1,2) and (5,6)
    kp[0, RAW_PART_NAMES.index("left_eye")] = torch.tensor([1.0, 2.0, 1.0])
    kp[0, RAW_PART_NAMES.index("right_eye")] = torch.tensor([5.0, 6.0, 1.0])
    merged = merge_symmetric_keypoints(kp)
    eye_idx = MERGED_PART_NAMES.index("eye")
    assert torch.allclose(merged[0, eye_idx, :2], torch.tensor([3.0, 4.0]))
    assert merged[0, eye_idx, 2].item() == 1.0


def test_only_left_visible_uses_left() -> None:
    kp = _make_raw_kp()
    kp[0, RAW_PART_NAMES.index("left_wing")] = torch.tensor([3.0, 4.0, 1.0])
    kp[0, RAW_PART_NAMES.index("right_wing")] = torch.tensor([9.0, 9.0, 0.0])
    merged = merge_symmetric_keypoints(kp)
    wing_idx = MERGED_PART_NAMES.index("wing")
    assert torch.allclose(merged[0, wing_idx, :2], torch.tensor([3.0, 4.0]))
    assert merged[0, wing_idx, 2].item() == 1.0


def test_only_right_visible_uses_right() -> None:
    kp = _make_raw_kp()
    kp[0, RAW_PART_NAMES.index("left_leg")] = torch.tensor([9.0, 9.0, 0.0])
    kp[0, RAW_PART_NAMES.index("right_leg")] = torch.tensor([7.0, 2.0, 1.0])
    merged = merge_symmetric_keypoints(kp)
    leg_idx = MERGED_PART_NAMES.index("leg")
    assert torch.allclose(merged[0, leg_idx, :2], torch.tensor([7.0, 2.0]))
    assert merged[0, leg_idx, 2].item() == 1.0


def test_neither_visible_zeros() -> None:
    kp = _make_raw_kp()
    merged = merge_symmetric_keypoints(kp)
    eye_idx = MERGED_PART_NAMES.index("eye")
    assert merged[0, eye_idx, 2].item() == 0.0


def test_nonsymmetric_parts_pass_through() -> None:
    kp = _make_raw_kp()
    kp[0, RAW_PART_NAMES.index("beak")] = torch.tensor([4.0, 5.0, 1.0])
    merged = merge_symmetric_keypoints(kp)
    beak_idx = MERGED_PART_NAMES.index("beak")
    assert torch.allclose(merged[0, beak_idx, :2], torch.tensor([4.0, 5.0]))
    assert merged[0, beak_idx, 2].item() == 1.0
