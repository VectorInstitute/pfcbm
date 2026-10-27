"""Tests for PartAttention."""

from __future__ import annotations

import math

import torch

from pfcbm.models.part_attention import PartAttention


def _patch_coords(g: int) -> torch.Tensor:
    ri = torch.arange(g).float()
    r, c = torch.meshgrid(ri, ri, indexing="ij")
    return torch.stack([r, c], -1).reshape(-1, 2)


def test_shapes() -> None:
    torch.manual_seed(0)
    B, N, D, P, d = 4, 1024, 768, 14, 384
    layer = PartAttention(feat_dim=D, num_parts=P, d_attn=d)
    x = torch.randn(B, N, D)
    gate = torch.rand(B, N)
    coords = _patch_coords(32)
    tokens, attn, centroids = layer(x, gate, coords)
    assert tokens.shape == (B, P, d)
    assert attn.shape == (B, P, N)
    assert centroids.shape == (B, P, 2)


def test_attention_rows_sum_to_one() -> None:
    layer = PartAttention(feat_dim=32, num_parts=4, d_attn=16)
    x = torch.randn(2, 25, 32)
    gate = torch.rand(2, 25)
    _, attn, _ = layer(x, gate)
    sums = attn.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_gate_concentrates_attention() -> None:
    """With all gate mass on a single patch, attention should concentrate."""
    torch.manual_seed(0)
    layer = PartAttention(feat_dim=16, num_parts=3, d_attn=16)
    x = torch.randn(1, 64, 16)
    gate = torch.full((1, 64), 1e-6)
    gate[0, 7] = 1.0
    _, attn, _ = layer(x, gate)
    assert attn[0, :, 7].min() > 0.95


def test_centroid_matches_known_answer() -> None:
    """When attention is a one-hot at patch (r, c), centroid == (r, c)."""
    grid = 8
    N = grid * grid
    coords = _patch_coords(grid)
    layer = PartAttention(feat_dim=8, num_parts=1, d_attn=8)
    x = torch.randn(1, N, 8)
    gate = torch.full((1, N), 1e-6)
    # Target patch index 17 -> (row=2, col=1)
    gate[0, 17] = 1.0
    _, _, centroids = layer(x, gate, coords)
    assert centroids.shape == (1, 1, 2)
    assert torch.allclose(
        centroids[0, 0], torch.tensor([2.0, 1.0]), atol=0.05
    )


def test_gradients_reach_queries_and_projections() -> None:
    layer = PartAttention(feat_dim=16, num_parts=3, d_attn=16)
    x = torch.randn(2, 20, 16)
    gate = torch.rand(2, 20)
    tokens, _, _ = layer(x, gate)
    tokens.sum().backward()
    assert layer.part_queries.grad is not None
    assert torch.isfinite(layer.part_queries.grad).all()
    for m in (layer.W_q, layer.W_k, layer.W_v):
        for p in m.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# Spatial prior tests
# ---------------------------------------------------------------------------

def test_prior_parameters_initialized_correctly() -> None:
    """prior_mu initialized from mean_keypoints; prior_log_sigma = log(5)."""
    P = 4
    mean_kp = torch.arange(P * 2, dtype=torch.float32).reshape(P, 2)
    layer = PartAttention(feat_dim=8, num_parts=P, d_attn=8,
                          use_spatial_prior=True, mean_keypoints=mean_kp)
    assert torch.allclose(layer.prior_mu.data, mean_kp)
    assert torch.allclose(
        layer.prior_log_sigma.data,
        torch.full((P,), math.log(5.0)),
        atol=1e-5,
    )

    layer_no_kp = PartAttention(feat_dim=8, num_parts=P, d_attn=8,
                                use_spatial_prior=True, mean_keypoints=None)
    assert torch.allclose(layer_no_kp.prior_mu.data, torch.zeros(P, 2))


def test_no_prior_flag_has_no_prior_parameters() -> None:
    """use_spatial_prior=False must not register prior_mu / prior_log_sigma."""
    layer = PartAttention(feat_dim=8, num_parts=3, d_attn=8,
                          use_spatial_prior=False)
    assert not hasattr(layer, "prior_mu")
    assert not hasattr(layer, "prior_log_sigma")


def test_prior_raises_without_patch_coords() -> None:
    """use_spatial_prior=True without patch_coords must raise ValueError."""
    layer = PartAttention(feat_dim=8, num_parts=2, d_attn=8,
                          use_spatial_prior=True)
    x = torch.randn(1, 16, 8)
    gate = torch.rand(1, 16)
    try:
        layer(x, gate)
    except ValueError:
        return
    raise AssertionError("expected ValueError when patch_coords is None with prior")


def test_prior_biases_attention_toward_initialized_location() -> None:
    """With QK zeroed and a sharp prior, centroids should be near mu_k."""
    torch.manual_seed(7)
    grid = 8
    N = grid * grid
    P = 2
    coords = _patch_coords(grid)

    mean_kp = torch.tensor([[2.0, 2.0], [5.0, 5.0]])
    layer = PartAttention(feat_dim=16, num_parts=P, d_attn=16,
                          use_spatial_prior=True, mean_keypoints=mean_kp)

    with torch.no_grad():
        layer.part_queries.zero_()
        layer.W_q.weight.zero_()
        layer.W_k.weight.zero_()
        layer.prior_log_sigma.fill_(math.log(0.5))

    x = torch.randn(1, N, 16)
    gate = torch.ones(1, N)
    _, _, centroids = layer(x, gate, coords)

    assert torch.allclose(centroids[0, 0], mean_kp[0], atol=0.5), \
        f"part 0 centroid {centroids[0, 0]} expected near {mean_kp[0]}"
    assert torch.allclose(centroids[0, 1], mean_kp[1], atol=0.5), \
        f"part 1 centroid {centroids[0, 1]} expected near {mean_kp[1]}"


def test_gradients_reach_prior_parameters() -> None:
    """Gradients must reach prior_mu and prior_log_sigma."""
    torch.manual_seed(0)
    grid = 8
    N = grid * grid
    P = 3
    coords = _patch_coords(grid)

    mean_kp = torch.rand(P, 2) * (grid - 1)
    layer = PartAttention(feat_dim=16, num_parts=P, d_attn=16,
                          use_spatial_prior=True, mean_keypoints=mean_kp)
    x = torch.randn(2, N, 16)
    gate = torch.rand(2, N)
    tokens, _, _ = layer(x, gate, coords)
    tokens.sum().backward()

    assert layer.prior_mu.grad is not None
    assert torch.isfinite(layer.prior_mu.grad).all()
    assert layer.prior_log_sigma.grad is not None
    assert torch.isfinite(layer.prior_log_sigma.grad).all()


def test_prior_output_shapes_unchanged() -> None:
    """Enabling spatial_prior must not change output tensor shapes."""
    torch.manual_seed(0)
    B, grid, D, P, d = 4, 8, 32, 3, 16
    N = grid * grid
    coords = _patch_coords(grid)
    mean_kp = torch.rand(P, 2) * (grid - 1)

    layer = PartAttention(feat_dim=D, num_parts=P, d_attn=d,
                          use_spatial_prior=True, mean_keypoints=mean_kp)
    x = torch.randn(B, N, D)
    gate = torch.rand(B, N)
    tokens, attn, centroids = layer(x, gate, coords)

    assert tokens.shape == (B, P, d)
    assert attn.shape == (B, P, N)
    assert centroids.shape == (B, P, 2)
