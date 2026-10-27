"""Curated concept_idx -> part mapping for CUB-200 attributes.

PF-CBM uses a *curated* mapping rather than substring matching at runtime:
the full 312-row mapping is exported to a CSV so it can be audited by hand,
version-controlled, and loaded deterministically. This module both builds
the mapping (from CUB's ``attributes.txt``) and loads it.

Parts:
    12 anatomical parts matching :mod:`pfcbm.data.symmetric_kp`:
        back, beak, belly, breast, crown, forehead, eye, leg, wing,
        nape, tail, throat

Global attributes (``has_size::*`` and ``has_shape::*``) are not tied to a
part. Each reads from a dedicated global token produced by
:class:`pfcbm.models.global_attention.GlobalTokenAttention`, not from the
part tokens. Their ``part_name`` is the string ``"None"`` in the CSV and
``None`` in the returned dict. ``primary_color`` attributes are part-routed
to the wing.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, Optional

from pfcbm.data.symmetric_kp import MERGED_PART_NAMES

CONCEPT_PART_MAP_CSV = str(
    Path(__file__).with_name("cub200_concept_part_map.csv")
)

PARTS = list(MERGED_PART_NAMES)  # 12 anatomical parts

# Substring -> part (used only as a bootstrap to generate the CSV; the CSV is
# the source of truth after the first run).
_RULES: list[tuple[str, Optional[str]]] = [
    # Explicit hits (checked in order)
    ("bill_shape", "beak"),
    ("bill_length", "beak"),
    ("bill_color", "beak"),
    ("bill", "beak"),
    ("crown_color", "crown"),
    ("forehead_color", "forehead"),
    ("eye_color", "eye"),
    ("nape_color", "nape"),
    ("throat_color", "throat"),
    ("breast_color", "breast"),
    ("breast_pattern", "breast"),
    ("belly_color", "belly"),
    ("belly_pattern", "belly"),
    ("back_color", "back"),
    ("back_pattern", "back"),
    ("tail_shape", "tail"),
    ("tail_pattern", "tail"),
    ("upper_tail_color", "tail"),
    ("under_tail_color", "tail"),
    ("upperparts_color", "back"),
    ("underparts_color", "belly"),
    ("wing_shape", "wing"),
    ("wing_color", "wing"),
    ("wing_pattern", "wing"),
    ("primary_color", "wing"),  # primary feathers live on the wing
    ("leg_color", "leg"),
    ("head_pattern", "crown"),  # broad head pattern -> crown
    # Global
    ("size", None),
    ("shape", None),  # e.g., "has_shape::perching_like"
]


def _normalize_attr(name: str) -> str:
    """Lowercase + strip so matching is stable across CUB file variants."""
    return name.strip().lower()


def _guess_part(name: str) -> Optional[str]:
    """Return the canonical part for a CUB attribute name, or ``None``."""
    lower = _normalize_attr(name)
    for key, part in _RULES:
        if key in lower:
            return part
    return None


def build_concept_part_map_from_names(
    attribute_names: list[str],
) -> list[tuple[int, str, Optional[str]]]:
    """Build the triplet list ``(concept_idx, attribute_name, part_or_None)``.

    Uses curated substring rules. Intended to be dumped to CSV once, then
    audited and committed.
    """
    rows: list[tuple[int, str, Optional[str]]] = []
    for idx, name in enumerate(attribute_names):
        part = _guess_part(name)
        if part is not None and part not in PARTS:
            raise ValueError(f"rule returned unknown part {part!r} for {name!r}")
        rows.append((idx, name, part))
    return rows


def save_concept_part_map(
    rows: list[tuple[int, str, Optional[str]]],
    path: str = CONCEPT_PART_MAP_CSV,
) -> None:
    """Write the mapping to disk so it can be audited by hand."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["concept_idx", "attribute_name", "part_name", "is_global"])
        for idx, name, part in rows:
            is_global = part is None
            w.writerow([idx, name, "None" if is_global else part, int(is_global)])


def load_concept_part_map(
    path: str = CONCEPT_PART_MAP_CSV,
) -> Dict[int, Optional[str]]:
    """Return ``{concept_idx: part_name or None}`` from the audited CSV."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Concept-part map missing: {path}\n"
            "Generate it once from your CUB root and commit the CSV, e.g.\n"
            "  python scripts/build_concept_part_map.py "
            "--dataset-root /path/to/CUB_200_2011"
        )
    mapping: Dict[int, Optional[str]] = {}
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            idx = int(row["concept_idx"])
            part = row["part_name"].strip()
            mapping[idx] = None if part == "None" else part
    # Sanity check: dense keys 0..N-1, parts valid.
    if not mapping:
        raise RuntimeError(f"empty concept-part map at {path}")
    expected = set(range(len(mapping)))
    if set(mapping.keys()) != expected:
        raise ValueError("concept_part_map indices are not dense 0..N-1")
    for idx, part in mapping.items():
        if part is not None and part not in PARTS:
            raise ValueError(f"concept {idx} maps to unknown part {part!r}")
    return mapping
