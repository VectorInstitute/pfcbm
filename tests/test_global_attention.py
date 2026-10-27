"""Tests for GlobalTokenAttention."""

from __future__ import annotations

import torch

from pfcbm.models.global_attention import GlobalTokenAttention


def test_output_shapes() -> None:
    B, N, D, G, d_attn = 3, 64, 32, 2, 16
    mod = GlobalTokenAttention(D, G, d_attn)
    feats = torch.randn(B, N, D)
    gate = torch.rand(B, N)
    tokens, attn = mod(feats, gate)
    assert tokens.shape == (B, G, d_attn)
    assert attn.shape == (B, G, N)


def test_attention_rows_sum_to_one() -> None:
    mod = GlobalTokenAttention(16, 2, 8)
    feats = torch.randn(4, 32, 16)
    gate = torch.rand(4, 32)
    _, attn = mod(feats, gate)
    row_sums = attn.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_disabled_returns_none() -> None:
    mod = GlobalTokenAttention(16, 0, 8)
    feats = torch.randn(2, 10, 16)
    gate = torch.rand(2, 10)
    tokens, attn = mod(feats, gate)
    assert tokens is None
    assert attn is None


def test_no_spatial_prior_params() -> None:
    mod = GlobalTokenAttention(32, 3, 16)
    param_names = [n for n, _ in mod.named_parameters()]
    assert not any("prior" in n for n in param_names), (
        f"found spatial prior params: {[n for n in param_names if 'prior' in n]}"
    )


def test_gate_suppresses_background() -> None:
    """Patches with gate=0 should receive near-zero attention weight."""
    torch.manual_seed(42)
    mod = GlobalTokenAttention(16, 1, 8)
    B, N = 2, 20
    feats = torch.randn(B, N, 16)
    # First 10 patches: gate=0 (background); last 10: gate=1 (foreground)
    gate = torch.zeros(B, N)
    gate[:, 10:] = 1.0
    _, attn = mod(feats, gate)  # [B, 1, N]
    bg_attn = attn[:, 0, :10].sum(dim=-1)   # total attention on background
    fg_attn = attn[:, 0, 10:].sum(dim=-1)   # total attention on foreground
    assert (fg_attn > bg_attn).all(), "foreground should attract more attention than background"


def test_gradients_flow() -> None:
    mod = GlobalTokenAttention(16, 2, 8)
    feats = torch.randn(2, 10, 16, requires_grad=True)
    gate = torch.rand(2, 10)
    tokens, _ = mod(feats, gate)
    tokens.sum().backward()
    assert feats.grad is not None
    for name, p in mod.named_parameters():
        assert p.grad is not None, f"no grad for {name}"


def test_single_global_token() -> None:
    mod = GlobalTokenAttention(32, 1, 16)
    feats = torch.randn(3, 50, 32)
    gate = torch.rand(3, 50)
    tokens, attn = mod(feats, gate)
    assert tokens.shape == (3, 1, 16)
    assert attn.shape == (3, 1, 50)
