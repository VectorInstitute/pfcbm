"""Tests for part-routed attribute heads."""

from __future__ import annotations

import torch

from pfcbm.models.attribute_heads import AttributeHeads


def _make_heads(C=6, P=4, D=16, num_global_tokens=1):
    c2p = torch.tensor([0, 1, 2, 3, -1, -1])
    mask = torch.tensor([False, False, False, False, True, True])
    return AttributeHeads(D, C, P, c2p, mask, num_global_tokens=num_global_tokens)


def test_shapes_and_temperature_clamp() -> None:
    C, P, D = 6, 4, 16
    heads = _make_heads(C, P, D)
    x = torch.randn(3, P, D)
    g = torch.randn(3, 1, D)
    logits, tau = heads(x, g)
    assert logits.shape == (3, C)
    assert tau.shape == (C,)
    with torch.no_grad():
        heads.log_temperature.fill_(-10.0)
    _, tau_low = heads(x, g)
    assert (tau_low >= 0.5 - 1e-6).all()


def test_part_routed_concept_depends_only_on_its_part() -> None:
    C, P, D = 6, 4, 8
    heads = _make_heads(C, P, D)
    x = torch.randn(1, P, D)
    g = torch.randn(1, 1, D)
    logits_a, _ = heads(x, g)
    x_mod = x.clone()
    x_mod[:, 2, :] += 10.0  # perturb only part 2
    logits_b, _ = heads(x_mod, g)

    # concept 2 routes to part 2 -> must change
    assert not torch.allclose(logits_a[:, 2], logits_b[:, 2])
    # concepts routed to other parts must NOT change
    for c in (0, 1, 3):
        assert torch.allclose(logits_a[:, c], logits_b[:, c], atol=1e-5)


def test_global_concept_reads_only_its_global_token() -> None:
    C, P, D = 6, 4, 8
    heads = _make_heads(C, P, D)
    x = torch.randn(1, P, D)
    g = torch.randn(1, 1, D)
    logits_a, _ = heads(x, g)

    # Perturbing global token changes global concepts (indices 4, 5).
    g_mod = g.clone()
    g_mod[:, 0, :] += 10.0
    logits_b, _ = heads(x, g_mod)
    assert not torch.allclose(logits_a[:, 4], logits_b[:, 4])
    assert not torch.allclose(logits_a[:, 5], logits_b[:, 5])

    # Perturbing any part token must NOT change global concepts.
    for p in range(P):
        x_mod = x.clone()
        x_mod[:, p, :] += 10.0
        logits_c, _ = heads(x_mod, g)
        assert torch.allclose(logits_a[:, 4], logits_c[:, 4], atol=1e-5)
        assert torch.allclose(logits_a[:, 5], logits_c[:, 5], atol=1e-5)


def test_two_global_tokens_route_independently() -> None:
    """With G=2 global tokens, concepts on different tokens respond independently."""
    C, P, D = 4, 2, 8
    c2p = torch.tensor([0, 1, -1, -1])
    mask = torch.tensor([False, False, True, True])
    # concept 2 -> global token 0; concept 3 -> global token 1
    gti = torch.tensor([-1, -1, 0, 1])
    heads = AttributeHeads(D, C, P, c2p, mask, num_global_tokens=2, global_token_idx=gti)
    x = torch.randn(1, P, D)
    g = torch.randn(1, 2, D)

    logits_a, _ = heads(x, g)

    # Perturb global token 0 -> concept 2 changes, concept 3 unchanged.
    g0 = g.clone(); g0[:, 0, :] += 10.0
    logits_b, _ = heads(x, g0)
    assert not torch.allclose(logits_a[:, 2], logits_b[:, 2])
    assert torch.allclose(logits_a[:, 3], logits_b[:, 3], atol=1e-5)

    # Perturb global token 1 -> concept 3 changes, concept 2 unchanged.
    g1 = g.clone(); g1[:, 1, :] += 10.0
    logits_c, _ = heads(x, g1)
    assert torch.allclose(logits_a[:, 2], logits_c[:, 2], atol=1e-5)
    assert not torch.allclose(logits_a[:, 3], logits_c[:, 3])


def test_no_global_concepts_accepts_none() -> None:
    """When there are no global concepts, global_tokens=None is valid."""
    C, P, D = 4, 3, 8
    c2p = torch.tensor([0, 1, 2, 0])
    mask = torch.zeros(C, dtype=torch.bool)
    heads = AttributeHeads(D, C, P, c2p, mask, num_global_tokens=0)
    x = torch.randn(2, P, D)
    logits, tau = heads(x, None)
    assert logits.shape == (2, C)


def test_misconfig_raises_when_global_concepts_but_no_global_tokens() -> None:
    C, P, D = 4, 2, 8
    c2p = torch.tensor([0, 1, -1, -1])
    mask = torch.tensor([False, False, True, True])
    try:
        AttributeHeads(D, C, P, c2p, mask, num_global_tokens=0)
        assert False, "should have raised"
    except ValueError:
        pass


def test_explicit_global_token_idx_out_of_range_raises() -> None:
    C, P, D = 4, 2, 8
    c2p = torch.tensor([0, 1, -1, -1])
    mask = torch.tensor([False, False, True, True])
    gti = torch.tensor([-1, -1, 0, 5])  # 5 is out of range for num_global_tokens=2
    try:
        AttributeHeads(D, C, P, c2p, mask, num_global_tokens=2, global_token_idx=gti)
        assert False, "should have raised"
    except ValueError:
        pass


def test_explicit_global_token_idx_negative_for_global_concept_raises() -> None:
    C, P, D = 4, 2, 8
    c2p = torch.tensor([0, 1, -1, -1])
    mask = torch.tensor([False, False, True, True])
    gti = torch.tensor([-1, -1, -1, 0])  # global concept 2 has -1 (invalid)
    try:
        AttributeHeads(D, C, P, c2p, mask, num_global_tokens=1, global_token_idx=gti)
        assert False, "should have raised"
    except ValueError:
        pass


def test_explicit_global_token_idx_nonminus1_for_part_concept_raises() -> None:
    C, P, D = 4, 2, 8
    c2p = torch.tensor([0, 1, -1, -1])
    mask = torch.tensor([False, False, True, True])
    gti = torch.tensor([-1, 0, 0, 0])  # part concept 1 has 0 (should be -1)
    try:
        AttributeHeads(D, C, P, c2p, mask, num_global_tokens=1, global_token_idx=gti)
        assert False, "should have raised"
    except ValueError:
        pass


def test_multi_global_tokens_without_explicit_idx_warns() -> None:
    import warnings
    C, P, D = 4, 2, 8
    c2p = torch.tensor([0, 1, -1, -1])
    mask = torch.tensor([False, False, True, True])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        AttributeHeads(D, C, P, c2p, mask, num_global_tokens=3)
    assert len(w) == 1
    assert issubclass(w[0].category, UserWarning)
    assert "token 0" in str(w[0].message)


def test_gradients_flow() -> None:
    C, P, D = 5, 3, 8
    c2p = torch.tensor([0, 1, 2, -1, -1])
    mask = torch.tensor([False, False, False, True, True])
    heads = AttributeHeads(D, C, P, c2p, mask)
    x = torch.randn(2, P, D, requires_grad=True)
    g = torch.randn(2, 1, D, requires_grad=True)
    logits, tau = heads(x, g)
    (logits / tau.unsqueeze(0)).sum().backward()
    assert x.grad is not None
    assert g.grad is not None
    for name, p in heads.named_parameters():
        assert p.grad is not None, f"no grad for {name}"
