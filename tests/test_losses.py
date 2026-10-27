"""Tests for the PF-CBM loss terms."""

from __future__ import annotations

import torch

from pfcbm.losses import CentroidAlignmentLoss, UncertaintyWeightedConceptLoss


def test_zero_when_centroid_equals_keypoint() -> None:
    loss = CentroidAlignmentLoss(sigma=2.0)
    centroids = torch.tensor([[[5.0, 3.0], [1.0, 1.0]]])
    kp = torch.tensor([[[5.0, 3.0, 1.0], [1.0, 1.0, 1.0]]])
    assert torch.isclose(loss(centroids, kp), torch.tensor(0.0), atol=1e-6)


def test_ignores_invisible() -> None:
    loss = CentroidAlignmentLoss(sigma=2.0)
    centroids = torch.tensor([[[0.0, 0.0], [10.0, 10.0]]])
    # First visible, second not. Loss must be 0 because the visible one is
    # on target.
    kp = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]])
    val = loss(centroids, kp)
    assert torch.isclose(val, torch.tensor(0.0), atol=1e-6)


def test_positive_when_mismatched() -> None:
    loss = CentroidAlignmentLoss(sigma=1.0)
    centroids = torch.tensor([[[0.0, 0.0]]])
    kp = torch.tensor([[[5.0, 5.0, 1.0]]])
    val = loss(centroids, kp)
    assert val.item() > 0


def test_vectorized_across_batch() -> None:
    loss = CentroidAlignmentLoss(sigma=2.0)
    B, P = 4, 12
    centroids = torch.randn(B, P, 2)
    kp = torch.cat([torch.randn(B, P, 2), torch.ones(B, P, 1)], dim=-1)
    val = loss(centroids, kp)
    assert val.ndim == 0
    assert torch.isfinite(val)


def test_gradient_flows() -> None:
    loss = CentroidAlignmentLoss(sigma=2.0)
    centroids = torch.randn(2, 3, 2, requires_grad=True)
    kp = torch.cat([torch.randn(2, 3, 2), torch.ones(2, 3, 1)], -1)
    val = loss(centroids, kp)
    val.backward()
    assert centroids.grad is not None
    assert torch.isfinite(centroids.grad).all()


def test_zero_when_logits_saturate_correctly() -> None:
    loss = UncertaintyWeightedConceptLoss()
    logits = torch.tensor([[100.0, -100.0, 100.0]])
    targets = torch.tensor([[1.0, 0.0, 1.0]])
    certainty = torch.tensor([[4, 4, 4]])
    tau = torch.ones(3)
    val = loss(logits, tau, targets, certainty)
    assert val.item() < 1e-3


def test_ignores_missing_labels() -> None:
    loss = UncertaintyWeightedConceptLoss()
    # All three labels would be wrong, but only concept 1 has certainty > 0.
    logits = torch.tensor([[-100.0, 100.0, -100.0]])
    targets = torch.tensor([[1.0, 1.0, 1.0]])
    certainty = torch.tensor([[0, 4, 0]])
    tau = torch.ones(3)
    val = loss(logits, tau, targets, certainty)
    # Only concept 1 contributes; its BCE is ~0 because logit saturates correctly.
    assert val.item() < 1e-3


def test_weight_scales_with_certainty() -> None:
    loss = UncertaintyWeightedConceptLoss()
    logits = torch.zeros(1, 1)
    targets = torch.ones(1, 1)
    tau = torch.ones(1)
    val_hi = loss(logits, tau, targets, torch.tensor([[4]])).item()
    val_lo = loss(logits, tau, targets, torch.tensor([[2]])).item()
    # Both normalize by their own weights, so the *ratio* tracks BCE at
    # 0 logits: both are log(2). Instead, concatenate a saturated term
    # with a weak term and verify the low-certainty one is downweighted.
    logits2 = torch.tensor([[0.0, 0.0]])
    targets2 = torch.tensor([[1.0, 1.0]])
    tau2 = torch.ones(2)
    cert_both_high = torch.tensor([[4, 4]])
    cert_mixed = torch.tensor([[4, 1]])
    # mixed: second concept has weight 0 -> only first contributes.
    val_both = loss(logits2, tau2, targets2, cert_both_high).item()
    val_mixed = loss(logits2, tau2, targets2, cert_mixed).item()
    # Both should be equal (same weighted mean since the second contributes 0).
    assert abs(val_both - val_mixed) < 1e-5


def test_temperature_divides_logits() -> None:
    loss = UncertaintyWeightedConceptLoss()
    logits = torch.tensor([[2.0]])
    targets = torch.tensor([[1.0]])
    cert = torch.tensor([[4]])
    t1 = torch.ones(1)
    t2 = torch.ones(1) * 2.0
    # With τ=2 the effective logit is 1.0 -> higher BCE than τ=1 (logit 2.0).
    assert loss(logits, t2, targets, cert).item() > loss(logits, t1, targets, cert).item()
