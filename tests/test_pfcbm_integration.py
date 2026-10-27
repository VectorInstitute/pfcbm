"""End-to-end PF-CBM forward-pass / parameter-count sanity tests."""

from __future__ import annotations

import torch

from pfcbm.models.pfcbm import PFCBM


def _make_mapping(num_attributes: int, num_parts: int):
    c2p = torch.arange(num_attributes) % num_parts
    c2p[-5:] = -1
    mask = torch.zeros(num_attributes, dtype=torch.bool)
    mask[-5:] = True
    return c2p.long(), mask


def test_forward_shapes() -> None:
    c2p, mask = _make_mapping(312, 14)
    model = PFCBM(
        feat_dim=768, num_attributes=312, num_classes=200, num_parts=14,
        concept_to_part=c2p, global_concept_mask=mask,
        d_attn=384, gate_hidden=256, patch_grid=32,
    )
    x = torch.randn(2, 1024, 768)
    out = model(x)
    assert out["class_logits"].shape == (2, 200)
    assert out["concept_logits"].shape == (2, 312)
    assert out["concept_probs"].shape == (2, 312)
    assert out["attn"].shape == (2, 14, 1024)
    assert out["centroids"].shape == (2, 14, 2)
    assert out["gate"].shape == (2, 1024)
    assert torch.all(out["gate"] >= 0) and torch.all(out["gate"] <= 1)
    assert (out["temperature"] >= 0.5).all()
    assert (out["temperature"] <= 5.0).all()
    # Global token outputs
    assert out["global_tokens"].shape == (2, 1, 384)
    assert out["global_attn"].shape == (2, 1, 1024)


def test_forward_shapes_multiple_global_tokens() -> None:
    c2p, mask = _make_mapping(312, 14)
    model = PFCBM(
        feat_dim=768, num_attributes=312, num_classes=200, num_parts=14,
        concept_to_part=c2p, global_concept_mask=mask,
        d_attn=384, gate_hidden=256, patch_grid=32,
        num_global_tokens=3,
    )
    x = torch.randn(2, 1024, 768)
    out = model(x)
    assert out["global_tokens"].shape == (2, 3, 384)
    assert out["global_attn"].shape == (2, 3, 1024)
    assert out["class_logits"].shape == (2, 200)


def test_forward_shapes_no_global_tokens() -> None:
    """All concepts part-routed; global_attn and global_tokens are None."""
    num_attrs = 20
    c2p = torch.arange(num_attrs) % 5
    mask = torch.zeros(num_attrs, dtype=torch.bool)
    model = PFCBM(
        feat_dim=32, num_attributes=num_attrs, num_classes=10, num_parts=5,
        concept_to_part=c2p, global_concept_mask=mask,
        d_attn=16, gate_hidden=16, patch_grid=4,
        num_global_tokens=0,
    )
    x = torch.randn(2, 16, 32)
    out = model(x)
    assert out["global_attn"] is None
    assert out["global_tokens"] is None
    assert out["class_logits"].shape == (2, 10)


def test_parameter_count_reasonable() -> None:
    c2p, mask = _make_mapping(312, 14)
    model = PFCBM(
        feat_dim=768, num_attributes=312, num_classes=200, num_parts=14,
        concept_to_part=c2p, global_concept_mask=mask,
    )
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # GlobalTokenAttention adds ~886K over the original ~1.28M backbone.
    assert 1.5e6 < n < 2.8e6, f"got {n:,}"


def test_backward_flows_end_to_end() -> None:
    c2p, mask = _make_mapping(20, 5)
    model = PFCBM(
        feat_dim=32, num_attributes=20, num_classes=10, num_parts=5,
        concept_to_part=c2p, global_concept_mask=mask,
        d_attn=16, gate_hidden=16, patch_grid=4,
    )
    x = torch.randn(2, 16, 32)
    out = model(x)
    cls = torch.nn.functional.cross_entropy(
        out["class_logits"], torch.tensor([0, 1])
    )
    conc = out["concept_logits"].pow(2).mean()
    (cls + conc).backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"no grad for {name}"


def test_stage_parameter_partitions_are_disjoint_and_complete() -> None:
    c2p, mask = _make_mapping(20, 5)
    model = PFCBM(
        feat_dim=32, num_attributes=20, num_classes=10, num_parts=5,
        concept_to_part=c2p, global_concept_mask=mask,
        d_attn=16, gate_hidden=16, patch_grid=4,
    )
    s2_backbone = {id(p) for p in model.stage2_backbone_path()}
    s2_cls = {id(p) for p in model.stage2_classifier_path()}
    assert s2_backbone.isdisjoint(s2_cls)
    all_params = {id(p) for p in model.parameters() if p.requires_grad}
    assert (s2_backbone | s2_cls) == all_params
