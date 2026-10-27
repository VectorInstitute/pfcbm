"""Tests for SoftForegroundGate."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pfcbm.models.fg_gate import SoftForegroundGate


def test_shapes_and_range() -> None:
    gate = SoftForegroundGate(feat_dim=64, hidden_dim=32)
    x = torch.randn(2, 100, 64)
    g, logits = gate(x)
    assert g.shape == (2, 100)
    assert logits.shape == (2, 100)
    assert torch.all(g >= 0)
    assert torch.all(g <= 1)


def test_gradient_flows() -> None:
    gate = SoftForegroundGate(feat_dim=32, hidden_dim=16)
    x = torch.randn(3, 10, 32, requires_grad=False)
    _, logits = gate(x)
    logits.sum().backward()
    for p in gate.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_can_overfit_tiny_dataset() -> None:
    torch.manual_seed(0)
    gate = SoftForegroundGate(feat_dim=16, hidden_dim=32)
    # 10 synthetic examples with a planted linear FG rule.
    x = torch.randn(10, 50, 16)
    w = torch.randn(16)
    y = (x @ w > 0).float()

    opt = torch.optim.AdamW(gate.parameters(), lr=3e-2)
    losses = []
    for _ in range(300):
        _, logits = gate(x)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < 0.1, f"final loss {losses[-1]:.4f}"


def test_rejects_wrong_shape() -> None:
    gate = SoftForegroundGate(feat_dim=8)
    try:
        gate(torch.randn(5, 8))
    except ValueError:
        return
    raise AssertionError("expected ValueError for 2-D input")
