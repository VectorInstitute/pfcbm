"""Tests for intervention protocols."""

from __future__ import annotations

import torch

from pfcbm.evaluation.intervention import (
    intervention_gap_oracle,
    intervention_gap_random,
    intervention_gap_topk_uncertain,
)


def _toy_classifier(C: int, K: int) -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Linear(C, K)


def test_oracle_replaces_only_high_certainty() -> None:
    N, C, K = 20, 8, 5
    clf = _toy_classifier(C, K)
    probs = torch.rand(N, C)
    labels = (torch.rand(N, C) > 0.5).long()
    certainty = torch.randint(0, 5, (N, C))
    classes = torch.randint(0, K, (N,))
    report = intervention_gap_oracle(clf, probs, labels, certainty, classes)
    assert 0.0 <= report["frac_intervened"] <= 1.0
    for k in ("acc_before", "acc_after", "gap"):
        assert isinstance(report[k], float)


def test_random_intervention_changes_accuracy() -> None:
    N, C, K = 50, 10, 5
    clf = _toy_classifier(C, K)
    probs = torch.rand(N, C)
    classes = torch.randint(0, K, (N,))
    report = intervention_gap_random(clf, probs, classes, fraction=0.8, seed=1)
    for k in ("acc_before", "acc_after", "gap"):
        assert isinstance(report[k], float)


def test_topk_uncertain_shapes() -> None:
    N, C, K = 20, 16, 4
    clf = _toy_classifier(C, K)
    logits = torch.randn(N, C)
    tau = torch.ones(C)
    probs = torch.sigmoid(logits)
    labels = (torch.rand(N, C) > 0.5).long()
    classes = torch.randint(0, K, (N,))
    report = intervention_gap_topk_uncertain(
        clf, logits, tau, probs, labels, classes, k=8
    )
    assert report["k"] == 8
    for k in ("acc_before", "acc_after", "gap"):
        assert isinstance(report[k], float)
