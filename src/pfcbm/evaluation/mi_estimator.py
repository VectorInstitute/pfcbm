"""Concept-class mutual information (leakage estimate).

Discretize each concept probability into bins and compute ``I(bin; class)``
from the empirical joint. Biased upward in small samples, but cheap and
comparable across configs.
"""

from __future__ import annotations

import numpy as np
import torch


def histogram_mi(
    concept_probs: torch.Tensor,
    class_labels: torch.Tensor,
    n_bins: int = 10,
) -> np.ndarray:
    """Returns ``[C]`` histogram-based mutual information (nats)."""
    probs = concept_probs.detach().cpu().numpy()
    cls = class_labels.detach().cpu().numpy().astype(np.int64)
    N, C = probs.shape

    num_classes = int(cls.max()) + 1
    mis = np.zeros(C, dtype=np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    for c in range(C):
        bin_idx = np.clip(
            np.digitize(probs[:, c], bin_edges[1:-1], right=False), 0, n_bins - 1
        )
        joint = np.zeros((n_bins, num_classes), dtype=np.float64)
        np.add.at(joint, (bin_idx, cls), 1.0)
        joint = joint / max(1, N)
        p_bin = joint.sum(axis=1, keepdims=True)
        p_cls = joint.sum(axis=0, keepdims=True)
        nz = joint > 0
        # Product only needs to be evaluated where joint > 0; elsewhere the
        # multiplicand is 0 anyway, so we avoid log(0) warnings.
        prod = p_bin @ p_cls
        mi = (joint[nz] * (np.log(joint[nz]) - np.log(prod[nz]))).sum()
        # Numerical floor
        mis[c] = float(max(0.0, mi))
    return mis
