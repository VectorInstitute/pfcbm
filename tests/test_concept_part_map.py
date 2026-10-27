"""Tests for the curated concept -> part mapping builder + loader."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from pfcbm.data.concept_part_map import (
    PARTS,
    build_concept_part_map_from_names,
    load_concept_part_map,
    save_concept_part_map,
)


SAMPLE_NAMES = [
    "has_bill_shape::dagger",
    "has_bill_length::short",
    "has_wing_color::red",
    "has_wing_shape::rounded",
    "has_wing_pattern::solid",
    "has_back_color::brown",
    "has_upperparts_color::olive",
    "has_underparts_color::yellow",
    "has_breast_color::blue",
    "has_breast_pattern::striped",
    "has_tail_shape::notched",
    "has_upper_tail_color::black",
    "has_throat_color::white",
    "has_eye_color::black",
    "has_forehead_color::red",
    "has_nape_color::grey",
    "has_belly_color::yellow",
    "has_belly_pattern::spotted",
    "has_primary_color::red",
    "has_leg_color::pink",
    "has_crown_color::black",
    "has_head_pattern::striped",
    "has_size::small",
    "has_shape::perching_like",
]


def test_builder_maps_every_concept() -> None:
    rows = build_concept_part_map_from_names(SAMPLE_NAMES)
    assert len(rows) == len(SAMPLE_NAMES)
    for idx, (row_idx, name, _) in enumerate(rows):
        assert row_idx == idx
        assert name == SAMPLE_NAMES[idx]


def test_builder_routes_specific_parts() -> None:
    rows = build_concept_part_map_from_names(SAMPLE_NAMES)
    by_name = {name: part for _, name, part in rows}
    assert by_name["has_bill_shape::dagger"] == "beak"
    assert by_name["has_wing_color::red"] == "wing"
    assert by_name["has_upperparts_color::olive"] == "back"
    assert by_name["has_underparts_color::yellow"] == "belly"
    assert by_name["has_upper_tail_color::black"] == "tail"
    assert by_name["has_primary_color::red"] == "wing"
    assert by_name["has_crown_color::black"] == "crown"
    assert by_name["has_head_pattern::striped"] == "crown"


def test_builder_routes_globals_to_none() -> None:
    rows = build_concept_part_map_from_names(SAMPLE_NAMES)
    by_name = {name: part for _, name, part in rows}
    assert by_name["has_size::small"] is None
    assert by_name["has_shape::perching_like"] is None


def test_builder_only_uses_known_parts() -> None:
    rows = build_concept_part_map_from_names(SAMPLE_NAMES)
    for _, _, part in rows:
        assert part is None or part in PARTS


def test_save_load_roundtrip(tmp_path: Path) -> None:
    rows = build_concept_part_map_from_names(SAMPLE_NAMES)
    out = tmp_path / "map.csv"
    save_concept_part_map(rows, str(out))
    loaded = load_concept_part_map(str(out))
    assert len(loaded) == len(SAMPLE_NAMES)
    for idx, _, part in rows:
        assert loaded[idx] == part


def test_load_rejects_non_dense_indices(tmp_path: Path) -> None:
    out = tmp_path / "bad.csv"
    with open(out, "w") as f:
        f.write("concept_idx,attribute_name,part_name,is_global\n")
        f.write("0,a,beak,0\n")
        f.write("2,c,wing,0\n")  # missing 1
    with pytest.raises(ValueError):
        load_concept_part_map(str(out))
