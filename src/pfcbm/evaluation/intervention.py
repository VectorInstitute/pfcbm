"""Concept interventions.

Three single-shot protocols:

* **Oracle**: replace predicted probs with GT where certainty is high.
* **Randomized**: replace concepts with uniform noise (counterfactual).
* **Top-k uncertain**: intervene on the k most uncertain concepts.

Extended single-shot protocols for Gaussian-prior experiments:

* **Oracle threshold sweep**: run oracle at each certainty threshold in
  {1, 2, 3, 4} to diagnose the distribution-shift drop at threshold=3.
* **Topk sweep**: run topk-uncertain for a range of k values.
* **Per-part intervention**: intervene only on concepts routed to a
  single anatomical part at a time.

Cumulative intervention curves (standard practice per Koh et al. 2020,
Zarlenga et al. 2022, Chauhan et al. 2023):

* Sweep k = 0 → C concepts intervened on per sample.
* Three selection policies: random, uncertainty, influence-weighted.
* Saved as ``intervention_curves.npz`` alongside ``results.json``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


_TOPK_SWEEP_KS = (1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 312)
_ORACLE_THRESHOLDS = (1, 2, 3, 4)


def _acc(classifier: torch.nn.Module, probs: torch.Tensor, labels: torch.Tensor) -> float:
    return float((classifier(probs).argmax(-1) == labels).float().mean().item())


def compute_soft_targets(
    concept_probs_train: torch.Tensor,   # [N_train, C]
    concept_labels_train: torch.Tensor,  # [N_train, C] binary int8
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-concept conditional means from training predictions.

    For each concept c:
      soft_pos[c] = mean predicted prob over training samples where GT=1
      soft_neg[c] = mean predicted prob over training samples where GT=0

    These are used as in-distribution replacements during intervention,
    avoiding the train/test distribution mismatch of hard binary 0/1 labels.

    Returns:
        soft_pos: [C] float tensor
        soft_neg: [C] float tensor
    """
    probs = concept_probs_train.float()
    labels = concept_labels_train.float()
    neg_labels = 1.0 - labels

    soft_pos = (probs * labels).sum(0) / labels.sum(0).clamp(min=1)
    soft_neg = (probs * neg_labels).sum(0) / neg_labels.sum(0).clamp(min=1)
    return soft_pos, soft_neg


def _concept_order(
    policy: str,
    concept_probs: torch.Tensor,     # [N, C]
    concept_logits: torch.Tensor,    # [N, C]  (may be None for non-uncertainty)
    temperature: torch.Tensor,       # scalar or [C]
    classifier: torch.nn.Module,
    seed: int,
) -> torch.Tensor:
    """Return [N, C] index tensor: order[i] = sorted concept indices for sample i."""
    N, C = concept_probs.shape
    if policy == "random":
        g = torch.Generator().manual_seed(seed)
        return torch.rand(N, C, generator=g).argsort(dim=-1)
    if policy == "uncertainty":
        # Most uncertain first: |prob - 0.5| ascending
        return (concept_probs - 0.5).abs().argsort(dim=-1)
    if policy == "influence":
        # Gradient-based input attribution: d(predicted class logit)/d(concept
        # prob), scaled by the prob itself. For a linear classifier this is
        # exactly W[predicted] (the previous linear-only implementation);
        # unlike indexing classifier.weight directly, autograd also works for
        # an MLP classifier.
        probs_grad = concept_probs.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = classifier(probs_grad)
            predicted = logits.argmax(-1)                           # [N]
            selected = logits.gather(1, predicted.unsqueeze(1)).squeeze(1)  # [N]
            grad = torch.autograd.grad(selected.sum(), probs_grad)[0]       # [N, C]
        score = (grad.detach() * concept_probs).abs()               # [N, C]
        return score.argsort(dim=-1, descending=True)
    raise ValueError(f"Unknown intervention policy {policy!r}. "
                     f"Choose from 'random', 'uncertainty', 'influence'.")


def intervention_curve(
    classifier: torch.nn.Module,
    concept_probs: torch.Tensor,           # [N, C]
    concept_labels: torch.Tensor,          # [N, C]
    concept_logits: torch.Tensor,          # [N, C]
    temperature: torch.Tensor,             # scalar or [C]
    class_labels: torch.Tensor,            # [N]
    policies: List[str] = ("random", "uncertainty", "influence"),
    soft_pos: Optional[torch.Tensor] = None,  # [C] mean predicted prob when GT=1
    soft_neg: Optional[torch.Tensor] = None,  # [C] mean predicted prob when GT=0
    seed: int = 0,
) -> Dict[str, Dict[str, list]]:
    """Compute cumulative intervention accuracy curves for each policy.

    Sweeps k = 0 → C concepts intervened on per sample and records accuracy.
    When *soft_pos* / *soft_neg* are provided (computed from training
    predictions via :func:`compute_soft_targets`), each intervened concept is
    replaced with the training conditional mean rather than a hard binary 0/1
    label, keeping the classifier inputs in-distribution.

    Args:
        classifier: concept → class module (linear or MLP).
        concept_probs: predicted concept probabilities ``[N, C]``.
        concept_labels: binary GT concept labels ``[N, C]``.
        concept_logits: raw logits before sigmoid ``[N, C]``.
        temperature: per-concept temperature ``[C]``.
        class_labels: ground-truth class indices ``[N]``.
        policies: selection policies to run.
        soft_pos: per-concept mean predicted prob when GT=1 ``[C]``.
            If None, hard binary 1.0 is used.
        soft_neg: per-concept mean predicted prob when GT=0 ``[C]``.
            If None, hard binary 0.0 is used.
        seed: RNG seed for the random policy.

    Returns:
        ``{policy: {"k_values": [...], "accuracies": [...]}}``
    """
    N, C = concept_probs.shape
    k_values = list(range(C + 1))
    gt = concept_labels.to(concept_probs.dtype)

    # Build per-sample replacement values: [N, C]
    if soft_pos is not None and soft_neg is not None:
        replacement = torch.where(gt.bool(), soft_pos.unsqueeze(0), soft_neg.unsqueeze(0))
    else:
        replacement = gt  # hard binary 0/1

    results: Dict[str, Dict[str, list]] = {}
    for policy in policies:
        order = _concept_order(
            policy, concept_probs, concept_logits, temperature, classifier, seed
        )  # [N, C]
        accs: List[float] = []
        current = concept_probs.clone()
        accs.append(_acc(classifier, current, class_labels))  # k = 0

        row = torch.arange(N)
        for k in range(1, C + 1):
            col = order[:, k - 1]                             # [N]
            current[row, col] = replacement[row, col]
            accs.append(_acc(classifier, current, class_labels))

        results[policy] = {"k_values": k_values, "accuracies": accs}
    return results


def intervention_gap_oracle(
    classifier: torch.nn.Module,
    concept_probs: torch.Tensor,           # [N, C]
    concept_labels: torch.Tensor,          # [N, C]
    concept_certainty: torch.Tensor,       # [N, C]
    class_labels: torch.Tensor,            # [N]
    certainty_threshold: int = 3,
    soft_pos: Optional[torch.Tensor] = None,  # [C] training conditional mean when GT=1
    soft_neg: Optional[torch.Tensor] = None,  # [C] training conditional mean when GT=0
) -> Dict[str, float]:
    """Replace predicted concepts with GT where ``cert >= threshold``.

    When *soft_pos* / *soft_neg* are provided, the replacement value is the
    training-split conditional mean rather than a hard binary 0/1 label,
    keeping the classifier input in-distribution.
    """
    cls_before = classifier(concept_probs).argmax(-1)
    acc_before = float((cls_before == class_labels).float().mean().item())

    replace = concept_certainty >= certainty_threshold
    gt = concept_labels.to(concept_probs.dtype)
    if soft_pos is not None and soft_neg is not None:
        replacement = torch.where(gt.bool(), soft_pos.unsqueeze(0), soft_neg.unsqueeze(0))
    else:
        replacement = gt
    replaced = torch.where(replace, replacement, concept_probs)
    cls_after = classifier(replaced).argmax(-1)
    acc_after = float((cls_after == class_labels).float().mean().item())
    return {
        "acc_before": acc_before,
        "acc_after": acc_after,
        "gap": acc_after - acc_before,
        "frac_intervened": float(replace.float().mean().item()),
    }


def intervention_gap_random(
    classifier: torch.nn.Module,
    concept_probs: torch.Tensor,
    class_labels: torch.Tensor,
    fraction: float = 0.5,
    seed: int = 0,
) -> Dict[str, float]:
    """Replace ``fraction`` of concepts per example with uniform noise."""
    N, C = concept_probs.shape
    g = torch.Generator().manual_seed(seed)
    mask = torch.rand(N, C, generator=g) < fraction
    noise = torch.rand(N, C, generator=g)
    noisy = torch.where(mask, noise, concept_probs)

    acc_before = float(
        (classifier(concept_probs).argmax(-1) == class_labels).float().mean().item()
    )
    acc_after = float(
        (classifier(noisy).argmax(-1) == class_labels).float().mean().item()
    )
    return {
        "acc_before": acc_before,
        "acc_after": acc_after,
        "gap": acc_before - acc_after,  # randomization should *hurt*
        "frac_intervened": fraction,
    }


def intervention_gap_topk_uncertain(
    classifier: torch.nn.Module,
    concept_logits: torch.Tensor,           # [N, C]
    temperature: torch.Tensor,              # [C]
    concept_probs: torch.Tensor,            # [N, C]
    concept_labels: torch.Tensor,           # [N, C]
    class_labels: torch.Tensor,
    k: int = 32,
) -> Dict[str, float]:
    """Replace the ``k`` most uncertain concepts (per example) with GT."""
    N, C = concept_probs.shape
    uncertainty = -(concept_logits / temperature.unsqueeze(0)).abs()  # less abs = more uncertain
    _, topk_idx = uncertainty.topk(k=min(k, C), dim=-1)  # [N, k]

    replaced = concept_probs.clone()
    row_idx = torch.arange(N).unsqueeze(-1).expand_as(topk_idx)
    replaced[row_idx, topk_idx] = concept_labels[row_idx, topk_idx].to(replaced.dtype)

    acc_before = float(
        (classifier(concept_probs).argmax(-1) == class_labels).float().mean().item()
    )
    acc_after = float(
        (classifier(replaced).argmax(-1) == class_labels).float().mean().item()
    )
    return {
        "acc_before": acc_before,
        "acc_after": acc_after,
        "gap": acc_after - acc_before,
        "k": k,
    }


def intervention_oracle_threshold_sweep(
    classifier: torch.nn.Module,
    concept_probs: torch.Tensor,
    concept_labels: torch.Tensor,
    concept_certainty: torch.Tensor,
    class_labels: torch.Tensor,
    thresholds: tuple = _ORACLE_THRESHOLDS,
    soft_pos: Optional[torch.Tensor] = None,
    soft_neg: Optional[torch.Tensor] = None,
) -> List[Dict]:
    """Oracle intervention at each certainty threshold.

    When *soft_pos* / *soft_neg* are provided, each threshold is evaluated
    under both hard and soft replacement, and the result dict includes
    ``gap_soft`` alongside the standard ``gap`` (hard replacement).
    Returns a list of dicts, one per threshold.
    """
    results = []
    for t in thresholds:
        r = intervention_gap_oracle(
            classifier, concept_probs, concept_labels, concept_certainty,
            class_labels, certainty_threshold=t,
        )
        if soft_pos is not None and soft_neg is not None:
            r_soft = intervention_gap_oracle(
                classifier, concept_probs, concept_labels, concept_certainty,
                class_labels, certainty_threshold=t,
                soft_pos=soft_pos, soft_neg=soft_neg,
            )
            r["gap_soft"] = r_soft["gap"]
            r["acc_after_soft"] = r_soft["acc_after"]
        results.append({"threshold": t, **r})
    return results


def intervention_topk_sweep(
    classifier: torch.nn.Module,
    concept_logits: torch.Tensor,
    temperature: torch.Tensor,
    concept_probs: torch.Tensor,
    concept_labels: torch.Tensor,
    class_labels: torch.Tensor,
    ks: tuple = _TOPK_SWEEP_KS,
) -> List[Dict]:
    """Topk-uncertain intervention across a range of k values.

    Produces the full intervention curve instead of the single k=32 datapoint.
    Returns a list of dicts, one per k value.
    """
    results = []
    for k in ks:
        r = intervention_gap_topk_uncertain(
            classifier, concept_logits, temperature,
            concept_probs, concept_labels, class_labels, k=k,
        )
        results.append(r)
    return results


def intervention_gap_by_part(
    classifier: torch.nn.Module,
    concept_probs: torch.Tensor,
    concept_labels: torch.Tensor,
    concept_certainty: torch.Tensor,
    class_labels: torch.Tensor,
    concept_to_part: torch.Tensor,
    num_parts: int,
    part_names: Optional[List[str]] = None,
    certainty_threshold: int = 3,
) -> List[Dict]:
    """Oracle intervention restricted to one anatomical part at a time.

    For each part p, replaces only concept probs whose CSV routing points
    to part p AND whose ground-truth certainty meets the threshold.
    All other concept probs are left unchanged.

    Returns a list of dicts (one per part) with keys:
        part_idx, part_name, acc_before, acc_after, gap,
        frac_intervened, num_concepts_in_part.
    """
    acc_before = _acc(classifier, concept_probs, class_labels)
    c2p = concept_to_part.cpu()

    results = []
    for p in range(num_parts):
        part_mask = (c2p == p).unsqueeze(0)                      # [1, C]
        cert_mask = (concept_certainty >= certainty_threshold)    # [N, C]
        intervene = part_mask & cert_mask                         # [N, C]

        replaced = torch.where(
            intervene,
            concept_labels.to(concept_probs.dtype),
            concept_probs,
        )
        acc_after = _acc(classifier, replaced, class_labels)
        results.append({
            "part_idx": p,
            "part_name": part_names[p] if part_names else str(p),
            "acc_before": acc_before,
            "acc_after": acc_after,
            "gap": acc_after - acc_before,
            "frac_intervened": float(intervene.float().mean().item()),
            "num_concepts_in_part": int((c2p == p).sum().item()),
        })
    return results
