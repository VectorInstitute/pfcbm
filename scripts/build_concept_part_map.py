#!/usr/bin/env python3
"""Generate the curated CUB concept <-> part mapping CSV.

Reads ``attributes.txt`` (the list of 312 CUB attribute names) from the
CUB root, applies the substring rules in
:mod:`pfcbm.data.concept_part_map`, and writes
``src/pfcbm/data/cub200_concept_part_map.csv``. The generated file is meant
to be reviewed by hand and committed.

Usage::

    python scripts/build_concept_part_map.py --dataset-root /path/to/CUB_200_2011

Flags:
    --output: override default CSV path
"""

from __future__ import annotations

import argparse

from pfcbm.data.concept_part_map import (
    CONCEPT_PART_MAP_CSV,
    build_concept_part_map_from_names,
    save_concept_part_map,
)
from pfcbm.data.cub200 import CUB200Dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, help="path to CUB_200_2011")
    parser.add_argument("--output", type=str, default=CONCEPT_PART_MAP_CSV)
    args = parser.parse_args()

    # Loading the dataset is the easiest way to get the canonical attribute order.
    ds = CUB200Dataset(args.dataset_root, split="test")  # split doesn't matter here
    rows = build_concept_part_map_from_names(ds.concept_names)
    save_concept_part_map(rows, args.output)

    num_global = sum(1 for _, _, p in rows if p is None)
    print(f"Wrote {len(rows)} rows to {args.output} ({num_global} global / "
          f"{len(rows) - num_global} part-routed)")


if __name__ == "__main__":
    main()
