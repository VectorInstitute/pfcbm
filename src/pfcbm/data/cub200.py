"""CUB-200-2011 dataset wrapper.

Expects the canonical CUB directory layout:

::

    CUB_200_2011/
        images.txt
        classes.txt
        image_class_labels.txt
        train_test_split.txt
        bounding_boxes.txt
        attributes/
            attributes.txt                # optional (names)
            image_attribute_labels.txt
        parts/
            parts.txt                     # optional (names)
            part_locs.txt
        images/
            001.Black_footed_Albatross/...

``attributes.txt`` (list of 312 names) is sometimes stored at the repo root
alongside CUB rather than inside ``attributes/``. We search both locations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from pfcbm.data.base import ConceptDataset


def _read_kv_int(path: str) -> Dict[int, int]:
    out: Dict[int, int] = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            out[int(parts[0])] = int(parts[1])
    return out


def _find_attributes_file(root: str) -> str:
    candidates = [
        os.path.join(root, "attributes.txt"),
        os.path.join(root, "attributes", "attributes.txt"),
        # CUB sometimes ships the file one level up from the dataset dir.
        os.path.join(os.path.dirname(root), "attributes.txt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "attributes.txt not found. Expected in CUB root or ./attributes/"
    )


class CUB200Dataset(ConceptDataset):
    """CUB-200 with 312 attributes, 15 part keypoints, bounding boxes.

    Args:
        root: path to the ``CUB_200_2011`` directory.
        split: ``"train"``, ``"val"``, or ``"test"``. CUB's native split only
            has train/test; when ``split="val"`` we carve the last
            ``val_fraction`` of the train split (seeded, class-stratified).
        val_fraction: fraction of train indices held out for validation.
        seed: RNG seed for the val split.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        val_fraction: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.root = root
        self.split = split

        # --- Image list ----------------------------------------------------
        image_paths = {}
        with open(os.path.join(root, "images.txt")) as f:
            for line in f:
                i, p = line.strip().split(" ", 1)
                image_paths[int(i)] = p
        self._image_paths = image_paths

        # --- Train/test split ---------------------------------------------
        is_train = _read_kv_int(os.path.join(root, "train_test_split.txt"))
        # --- Class labels (1-indexed in CUB) ------------------------------
        class_labels = _read_kv_int(
            os.path.join(root, "image_class_labels.txt")
        )

        # --- Bounding boxes ------------------------------------------------
        bboxes: Dict[int, Tuple[float, float, float, float]] = {}
        with open(os.path.join(root, "bounding_boxes.txt")) as f:
            for line in f:
                parts = line.split()
                img_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                bboxes[img_id] = (x, y, x + w, y + h)
        self._bboxes = bboxes

        # --- Part keypoints ------------------------------------------------
        # part_locs.txt: <image_id> <part_id> <x> <y> <visible>
        # 15 parts per image in fixed order.
        keypoints: Dict[int, np.ndarray] = {}
        with open(os.path.join(root, "parts", "part_locs.txt")) as f:
            for line in f:
                parts = line.split()
                img_id = int(parts[0])
                part_id = int(parts[1]) - 1
                x, y = float(parts[2]), float(parts[3])
                visible = int(float(parts[4]))
                if img_id not in keypoints:
                    keypoints[img_id] = np.zeros((15, 3), dtype=np.float32)
                keypoints[img_id][part_id] = [x, y, float(visible)]
        self._keypoints = keypoints

        # --- Attribute labels ---------------------------------------------
        # image_attribute_labels.txt:
        #   <image_id> <attribute_id> <is_present> <certainty_id> <time>
        attr_path = os.path.join(
            root, "attributes", "image_attribute_labels.txt"
        )
        attr_labels: Dict[int, np.ndarray] = {}
        attr_certainty: Dict[int, np.ndarray] = {}
        with open(attr_path) as f:
            for line in f:
                parts = line.split()
                img_id = int(parts[0])
                attr_id = int(parts[1]) - 1
                present = int(parts[2])
                cert = int(parts[3])
                if img_id not in attr_labels:
                    attr_labels[img_id] = np.zeros(312, dtype=np.int8)
                    attr_certainty[img_id] = np.zeros(312, dtype=np.int8)
                attr_labels[img_id][attr_id] = present
                attr_certainty[img_id][attr_id] = cert
        self._attr_labels = attr_labels
        self._attr_certainty = attr_certainty

        # --- Attribute & class names --------------------------------------
        attr_names: List[str] = []
        with open(_find_attributes_file(root)) as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    attr_names.append(parts[1])
        self.concept_names = attr_names

        class_names: List[str] = []
        with open(os.path.join(root, "classes.txt")) as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    class_names.append(parts[1])
        self.class_names = class_names

        # --- Build split indices ------------------------------------------
        train_ids = sorted(i for i, v in is_train.items() if v == 1)
        test_ids = sorted(i for i, v in is_train.items() if v == 0)

        if split == "test":
            indices = test_ids
        else:
            # Seeded, class-stratified val carve from train.
            rng = np.random.default_rng(seed)
            by_class: Dict[int, list[int]] = {}
            for i in train_ids:
                by_class.setdefault(class_labels[i], []).append(i)
            train_sel: list[int] = []
            val_sel: list[int] = []
            for cls, ids in sorted(by_class.items()):
                ids = list(ids)
                rng.shuffle(ids)
                n_val = max(1, int(round(len(ids) * val_fraction)))
                val_sel.extend(ids[:n_val])
                train_sel.extend(ids[n_val:])
            if split == "train":
                indices = sorted(train_sel)
            elif split == "val":
                indices = sorted(val_sel)
            else:
                raise ValueError(f"unknown split {split!r}")

        self.indices = indices
        self._class_labels = class_labels

        # Store per-image paths lookup
        self._img_root = os.path.join(root, "images")

    # ------------------------------------------------------------------
    # ConceptDataset API
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.indices)

    def get_image_id(self, idx: int) -> int:
        return self.indices[idx]

    def get_image(self, idx: int) -> Image.Image:
        img_id = self.indices[idx]
        path = os.path.join(self._img_root, self._image_paths[img_id])
        return Image.open(path).convert("RGB")

    def get_concept_labels(self, idx: int) -> np.ndarray:
        return self._attr_labels[self.indices[idx]].copy()

    def get_concept_certainty(self, idx: int) -> np.ndarray:
        return self._attr_certainty[self.indices[idx]].copy()

    def get_class_label(self, idx: int) -> int:
        # CUB class ids are 1-indexed; convert to 0-indexed.
        return int(self._class_labels[self.indices[idx]]) - 1

    def get_bbox(self, idx: int) -> Tuple[float, float, float, float]:
        return self._bboxes[self.indices[idx]]

    def get_part_keypoints(self, idx: int) -> np.ndarray:
        """Return raw CUB keypoints ``[15, 3]`` in ``(x, y, visible)`` order."""
        return self._keypoints[self.indices[idx]].copy()
