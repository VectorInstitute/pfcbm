"""Dataset factory: dispatch on ``cfg.dataset.name``.

CUB-200-2011 is the only dataset in this release. A new dataset plugs in by
adding a branch to each function below: a ``ConceptDataset`` subclass, a
concept-to-part map, and a part-name index.
"""

from __future__ import annotations

from typing import Dict, Optional


def build_dataset(dataset_name: str, root: str, split: str):
    """Return a ConceptDataset for the named dataset and split."""
    if dataset_name == "cub200":
        from pfcbm.data.cub200 import CUB200Dataset
        return CUB200Dataset(root, split=split)
    raise ValueError(f"unknown dataset {dataset_name!r}")


def get_concept_part_map(dataset_name: str) -> Dict[int, Optional[str]]:
    """Return {concept_idx: part_name | None} for the named dataset."""
    if dataset_name == "cub200":
        from pfcbm.data.concept_part_map import load_concept_part_map
        return load_concept_part_map()
    raise ValueError(f"no concept-part map for dataset {dataset_name!r}")


def get_part_name_to_idx(dataset_name: str) -> Dict[str, int]:
    """Return {part_name: part_index} for the named dataset."""
    if dataset_name == "cub200":
        from pfcbm.data.symmetric_kp import PART_NAME_TO_IDX
        return PART_NAME_TO_IDX
    raise ValueError(f"no part lookup for dataset {dataset_name!r}")
