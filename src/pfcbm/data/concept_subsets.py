"""Named concept subsets for CUB-200 experiments.

The canonical 112-concept subset used in the original CBM paper (Koh et al.,
2020, "Concept Bottleneck Models") is selected by keeping only the attributes
that are the majority label for at least 10 bird classes.  These 112
0-based indices into CUB's 312-attribute list are reproduced verbatim from
the ``generate_new_data.py`` docstring in the yewsiang/ConceptBottleneck repo.
"""

from __future__ import annotations

from typing import Dict, List, Optional

# 0-based indices into the full 312-attribute CUB list.
CBM_112_INDICES: List[int] = [
    1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44,
    45, 50, 51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90,
    91, 93, 99, 101, 106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134,
    145, 149, 151, 152, 153, 157, 158, 163, 164, 168, 172, 178, 179, 181,
    183, 187, 188, 193, 194, 196, 198, 202, 203, 208, 209, 211, 212, 213,
    218, 220, 221, 225, 235, 236, 238, 239, 240, 242, 243, 244, 249, 253,
    254, 259, 260, 262, 268, 274, 277, 283, 289, 292, 293, 294, 298, 299,
    304, 305, 308, 309, 310, 311,
]

assert len(CBM_112_INDICES) == 112, "CBM_112_INDICES must have exactly 112 entries"

_SUBSETS: Dict[str, List[int]] = {
    "cbm112": CBM_112_INDICES,
}


def get_subset_indices(name: str) -> List[int]:
    """Return the concept indices for a named subset.

    Args:
        name: subset key, e.g. ``"cbm112"``.

    Returns:
        List of 0-based indices into the full 312-attribute CUB list.
    """
    if name not in _SUBSETS:
        raise ValueError(
            f"Unknown concept subset {name!r}. Available: {list(_SUBSETS)}"
        )
    return list(_SUBSETS[name])
