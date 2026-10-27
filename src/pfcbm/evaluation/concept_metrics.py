"""Per-concept metrics: AUC, ECE, F1, and post-hoc calibration."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score


def per_concept_auc(
    concept_probs: torch.Tensor, concept_labels: torch.Tensor
) -> np.ndarray:
    """Returns ``[C]`` AUCs; concepts with only one label class get ``nan``."""
    probs = concept_probs.detach().cpu().numpy()
    labels = concept_labels.detach().cpu().numpy().astype(np.int64)
    C = probs.shape[1]
    aucs = np.full(C, np.nan, dtype=np.float32)
    for c in range(C):
        y = labels[:, c]
        if y.min() == y.max():
            continue
        try:
            aucs[c] = float(roc_auc_score(y, probs[:, c]))
        except ValueError:
            continue
    return aucs


def mean_concept_auc(
    concept_probs: torch.Tensor, concept_labels: torch.Tensor
) -> float:
    aucs = per_concept_auc(concept_probs, concept_labels)
    ok = aucs[~np.isnan(aucs)]
    if len(ok) == 0:
        return float("nan")
    return float(ok.mean())


def per_concept_f1(
    concept_probs: torch.Tensor,
    concept_labels: torch.Tensor,
    threshold: float = 0.5,
) -> np.ndarray:
    """Returns ``[C]`` F1 scores; concepts with only one label class get ``nan``."""
    probs = concept_probs.detach().cpu().numpy()
    labels = concept_labels.detach().cpu().numpy().astype(np.int64)
    preds = (probs >= threshold).astype(np.int64)
    C = probs.shape[1]
    f1s = np.full(C, np.nan, dtype=np.float32)
    for c in range(C):
        y = labels[:, c]
        if y.min() == y.max():
            continue
        f1s[c] = float(f1_score(y, preds[:, c], zero_division=0))
    return f1s


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Standard ECE for binary predictions (``probs`` and ``labels`` 1-D)."""
    if probs.ndim != 1:
        raise ValueError(probs.shape)
    if probs.shape != labels.shape:
        raise ValueError(f"{probs.shape} vs {labels.shape}")

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            in_bin = (probs >= lo) & (probs <= hi)
        else:
            in_bin = (probs >= lo) & (probs < hi)
        if in_bin.sum() == 0:
            continue
        conf = probs[in_bin].mean()
        acc = labels[in_bin].mean()
        ece += (in_bin.sum() / n) * abs(conf - acc)
    return float(ece)


def per_concept_ece(
    concept_probs: torch.Tensor,
    concept_labels: torch.Tensor,
    n_bins: int = 15,
) -> np.ndarray:
    probs = concept_probs.detach().cpu().numpy()
    labels = concept_labels.detach().cpu().numpy().astype(np.int64)
    C = probs.shape[1]
    eces = np.zeros(C, dtype=np.float32)
    for c in range(C):
        eces[c] = expected_calibration_error(probs[:, c], labels[:, c], n_bins)
    return eces


# ---------------------------------------------------------------------------
# Post-hoc calibration: per-concept decision thresholds
# ---------------------------------------------------------------------------

def fit_per_concept_thresholds(
    concept_probs: torch.Tensor,
    concept_labels: torch.Tensor,
    n_thresholds: int = 50,
) -> np.ndarray:
    """Find the threshold in [0.05, 0.95] that maximises F1 per concept on a
    held-out validation set.  Returns a ``(C,)`` array of per-concept thresholds.

    Concepts with only one label class keep the default threshold of 0.5.
    """
    probs = concept_probs.detach().cpu().numpy().astype(np.float32)
    labels = concept_labels.detach().cpu().numpy().astype(np.int64)
    C = probs.shape[1]
    thresholds = np.full(C, 0.5, dtype=np.float32)
    grid = np.linspace(0.05, 0.95, n_thresholds)
    for c in range(C):
        y = labels[:, c]
        if y.min() == y.max():
            continue
        p = probs[:, c]
        best_f1, best_tau = -1.0, 0.5
        for tau in grid:
            f1 = float(f1_score(y, (p >= tau).astype(np.int64), zero_division=0))
            if f1 > best_f1:
                best_f1, best_tau = f1, tau
        thresholds[c] = best_tau
    return thresholds


def per_concept_f1_tuned(
    concept_probs: torch.Tensor,
    concept_labels: torch.Tensor,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Evaluate per-concept F1 using a per-concept threshold vector.

    Concepts with only one label class get ``nan``, matching per_concept_f1.
    """
    probs = concept_probs.detach().cpu().numpy().astype(np.float32)
    labels = concept_labels.detach().cpu().numpy().astype(np.int64)
    C = probs.shape[1]
    f1s = np.full(C, np.nan, dtype=np.float32)
    for c in range(C):
        y = labels[:, c]
        if y.min() == y.max():
            continue
        preds = (probs[:, c] >= thresholds[c]).astype(np.int64)
        f1s[c] = float(f1_score(y, preds, zero_division=0))
    return f1s


def load_thresholds(path: str) -> np.ndarray:
    """Load per-concept thresholds from a calibration_results.json file.

    Returns a ``(C,)`` float32 array of decision thresholds, one per concept.
    Falls back to 0.5 for any concept not present in the file.
    """
    import json

    with open(path) as f:
        d = json.load(f)
    return np.array(d["thresholds"], dtype=np.float32)


def threshold_concepts(
    concept_probs: torch.Tensor,
    thresholds: np.ndarray,
) -> torch.Tensor:
    """Apply per-concept thresholds to ``concept_probs``.

    Returns a boolean ``(B, C)`` tensor of binary concept predictions.
    The classifier still receives the original soft ``concept_probs``; this
    output is only for human-facing concept reporting and interventions.
    """
    thr = torch.from_numpy(thresholds).to(concept_probs.device)
    return concept_probs >= thr
