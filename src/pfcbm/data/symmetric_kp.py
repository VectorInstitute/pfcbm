"""Symmetric keypoint merge for CUB-200.

CUB ships 15 part keypoints including bilateral (left/right) pairs for eye,
leg, and wing. For part-routed attention we collapse those 15 parts into 12
by merging each bilateral pair into a single anatomical part.

Merge rule per symmetric pair ``(L, R)``:
* both visible -> centroid, ``visible = 1``
* exactly one visible -> copy it, ``visible = 1``
* neither visible -> zeros, ``visible = 0``

The order of the merged 12 parts matches :data:`MERGED_PART_NAMES` below and
is the same ordering used by :mod:`pfcbm.data.concept_part_map`.
"""

from __future__ import annotations

import torch

RAW_PART_NAMES = [
    "back",
    "beak",
    "belly",
    "breast",
    "crown",
    "forehead",
    "left_eye",
    "left_leg",
    "left_wing",
    "nape",
    "right_eye",
    "right_leg",
    "right_wing",
    "tail",
    "throat",
]

MERGED_PART_NAMES = [
    "back",
    "beak",
    "belly",
    "breast",
    "crown",
    "forehead",
    "eye",
    "leg",
    "wing",
    "nape",
    "tail",
    "throat",
]

# For each merged part name, the indices into RAW_PART_NAMES that feed it.
_RAW_INDEX = {name: i for i, name in enumerate(RAW_PART_NAMES)}
_MERGE_MAP: dict[str, list[int]] = {
    "back":     [_RAW_INDEX["back"]],
    "beak":     [_RAW_INDEX["beak"]],
    "belly":    [_RAW_INDEX["belly"]],
    "breast":   [_RAW_INDEX["breast"]],
    "crown":    [_RAW_INDEX["crown"]],
    "forehead": [_RAW_INDEX["forehead"]],
    "eye":      [_RAW_INDEX["left_eye"], _RAW_INDEX["right_eye"]],
    "leg":      [_RAW_INDEX["left_leg"], _RAW_INDEX["right_leg"]],
    "wing":     [_RAW_INDEX["left_wing"], _RAW_INDEX["right_wing"]],
    "nape":     [_RAW_INDEX["nape"]],
    "tail":     [_RAW_INDEX["tail"]],
    "throat":   [_RAW_INDEX["throat"]],
}

NUM_MERGED_PARTS = len(MERGED_PART_NAMES)
assert NUM_MERGED_PARTS == 12
PART_NAME_TO_IDX = {name: i for i, name in enumerate(MERGED_PART_NAMES)}


def merge_symmetric_keypoints(raw_kp: torch.Tensor) -> torch.Tensor:
    """Merge bilateral keypoint pairs.

    Args:
        raw_kp: ``[..., 15, 3]`` of ``(row, col, visible)`` in patch units.

    Returns:
        ``[..., 12, 3]`` merged keypoints, same dtype / device as input.
    """
    if raw_kp.shape[-2] != 15 or raw_kp.shape[-1] != 3:
        raise ValueError(f"expected [..., 15, 3], got {tuple(raw_kp.shape)}")

    lead_shape = raw_kp.shape[:-2]
    merged = raw_kp.new_zeros(*lead_shape, NUM_MERGED_PARTS, 3)

    for merged_idx, name in enumerate(MERGED_PART_NAMES):
        raw_indices = _MERGE_MAP[name]
        if len(raw_indices) == 1:
            merged[..., merged_idx, :] = raw_kp[..., raw_indices[0], :]
            continue

        # Bilateral pair
        a = raw_kp[..., raw_indices[0], :]
        b = raw_kp[..., raw_indices[1], :]
        va = a[..., 2] > 0.5
        vb = b[..., 2] > 0.5

        pos_a = a[..., :2]
        pos_b = b[..., :2]

        both = va & vb
        only_a = va & ~vb
        only_b = vb & ~va

        pos = torch.zeros_like(pos_a)
        pos = torch.where(both.unsqueeze(-1), 0.5 * (pos_a + pos_b), pos)
        pos = torch.where(only_a.unsqueeze(-1), pos_a, pos)
        pos = torch.where(only_b.unsqueeze(-1), pos_b, pos)

        visible = (va | vb).to(raw_kp.dtype)

        merged[..., merged_idx, 0] = pos[..., 0]
        merged[..., merged_idx, 1] = pos[..., 1]
        merged[..., merged_idx, 2] = visible

    return merged
