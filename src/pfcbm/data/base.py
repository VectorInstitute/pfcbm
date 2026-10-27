"""ConceptDataset ABC and shared dataset contracts.

All downstream concept-supervised datasets implement this minimal interface
so training / evaluation code is dataset-agnostic.

``get_part_keypoints`` and ``get_bbox`` are optional hooks used by datasets
that carry spatial supervision (CUB-200). Datasets without them raise
``NotImplementedError`` and the alignment loss is disabled at config time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple


class ConceptDataset(ABC):
    """Abstract base for concept-supervised image datasets."""

    # Canonical list of concept / attribute names (length == C).
    concept_names: list[str]
    # Canonical list of class names (length == num_classes).
    class_names: list[str]

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def get_image(self, idx: int):
        """Return a PIL.Image for index ``idx`` (un-cropped, un-resized)."""
        ...

    @abstractmethod
    def get_concept_labels(self, idx: int):
        """Return per-concept binary labels (``[C]``, int8, values in {0, 1})."""
        ...

    @abstractmethod
    def get_concept_certainty(self, idx: int):
        """Return per-concept certainty (``[C]``, int8, values in {0, 1, 2, 3, 4}).

        ``0`` marks a missing label. ``1`` through ``4`` follow CUB's
        ``not_visible/guessing/probably/definitely`` scale.
        """
        ...

    @abstractmethod
    def get_class_label(self, idx: int) -> int:
        ...

    # --- Optional spatial supervision -------------------------------------

    def get_part_keypoints(self, idx: int):
        """Return raw part keypoints, a ``[K, 3]`` float array of
        ``(x, y, visible)`` in original-image pixels, in a fixed part order."""
        raise NotImplementedError

    def get_bbox(self, idx: int) -> Tuple[float, float, float, float]:
        """Return the object box ``(x1, y1, x2, y2)`` in pixels. Datasets
        without boxes should return the full image ``(0, 0, width, height)``."""
        raise NotImplementedError

    # --- Optional helpers -------------------------------------------------

    @property
    def concept_to_part_mapping(self) -> Optional[Dict[int, Optional[str]]]:
        return None
