"""Tests for concept<->class MI estimators."""

from __future__ import annotations

import torch

from pfcbm.evaluation.mi_estimator import histogram_mi


def test_histogram_mi_zero_on_independent_uniforms() -> None:
    torch.manual_seed(0)
    N, C, K = 5000, 5, 3
    probs = torch.rand(N, C)
    classes = torch.randint(0, K, (N,))
    mis = histogram_mi(probs, classes, n_bins=10)
    # Independent uniforms -> MI close to zero.
    assert mis.max() < 0.05


def test_histogram_mi_positive_when_informative() -> None:
    torch.manual_seed(0)
    N = 4000
    classes = torch.randint(0, 3, (N,))
    # probs[:, 0] literally encodes class identity
    probs = torch.zeros(N, 2)
    probs[:, 0] = classes.float() / 2.0
    probs[:, 1] = torch.rand(N)
    mis = histogram_mi(probs, classes, n_bins=10)
    assert mis[0] > 0.5
    assert mis[1] < 0.05
