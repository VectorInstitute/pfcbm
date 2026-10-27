#!/usr/bin/env python3
"""Evaluate a trained checkpoint on one split.

Usage::

    python scripts/evaluate.py --run-dir outputs/boxfree_prior_kp/seed0
    python scripts/evaluate.py --config boxfree_prior_kp --checkpoint path/to/best.pt \\
        --output results/eval_test.json [key=value ...]

With ``--run-dir`` the config saved by ``train.py`` is used and ``best.pt``
is evaluated by default. Writes ``<output>.json`` (scalar metrics and
intervention summaries), ``<output>_arrays.npz`` (per-concept arrays and raw
predictions), and ``<output>_intervention_curves.npz``.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pfcbm import experiment
from pfcbm.data.symmetric_kp import MERGED_PART_NAMES, merge_symmetric_keypoints
from pfcbm.evaluation.accuracy import top_k_accuracy
from pfcbm.evaluation.concept_metrics import (
    load_thresholds,
    mean_concept_auc,
    per_concept_auc,
    per_concept_ece,
    per_concept_f1,
    per_concept_f1_tuned,
    threshold_concepts,
)
from pfcbm.evaluation.intervention import (
    compute_soft_targets,
    intervention_curve,
    intervention_gap_by_part,
    intervention_gap_oracle,
    intervention_gap_random,
    intervention_gap_topk_uncertain,
    intervention_oracle_threshold_sweep,
    intervention_topk_sweep,
)
from pfcbm.evaluation.mi_estimator import histogram_mi
from pfcbm.evaluation.pointing_game import argmax_pointing, centroid_distance

OUTPUT_KEYS = ("class_logits", "concept_probs", "concept_logits", "attn", "centroids")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", help="training output directory (holds config.yaml)")
    p.add_argument("--config", help="packaged config name, when there is no run directory")
    p.add_argument("--checkpoint", help="default: <run-dir>/best.pt")
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--output", help="default: <run-dir>/eval_<split>.json")
    p.add_argument("--calibration", help="calibration.json from calibrate.py, for tuned-threshold F1")
    p.add_argument("overrides", nargs="*", help="config overrides, key=value")
    args = p.parse_args()

    cfg = experiment.resolve_config(args.run_dir, args.config, args.overrides)
    checkpoint = args.checkpoint or os.path.join(args.run_dir, "best.pt")
    output = args.output or os.path.join(args.run_dir, f"eval_{args.split}.json")
    stem = os.path.splitext(output)[0]

    model = experiment.load_model(cfg, checkpoint)
    cache = experiment.load_cache(cfg, args.split)
    out = experiment.forward_split(model, cache, OUTPUT_KEYS)
    heads = model.heads
    temperature = heads.log_temperature.exp().clamp(heads.temp_lo, heads.temp_hi).detach().cpu()
    probs, labels = out["concept_probs"], cache.concept_labels
    merged_kp = merge_symmetric_keypoints(cache.keypoints)

    aucs = per_concept_auc(probs, labels)
    eces = per_concept_ece(probs, labels)
    f1s = per_concept_f1(probs, labels)
    mis = histogram_mi(probs, cache.class_labels)
    mean_dist, per_part_dist = centroid_distance(out["centroids"], merged_kp)
    results = {
        "checkpoint": checkpoint,
        "split": args.split,
        "top1_acc": top_k_accuracy(out["class_logits"], cache.class_labels, k=1),
        "top5_acc": top_k_accuracy(out["class_logits"], cache.class_labels, k=5),
        "mean_concept_auc": mean_concept_auc(probs, labels),
        "mean_concept_ece": float(np.nanmean(eces)),
        "mean_concept_f1": float(np.nanmean(f1s)),
        "mean_concept_class_mi": float(np.nanmean(mis)),
        "pointing_argmax_acc": argmax_pointing(out["attn"], merged_kp, tolerance=1),
        "pointing_centroid_dist_mean": mean_dist,
    }

    arrays = dict(
        per_concept_auc=aucs,
        per_concept_ece=eces,
        per_concept_f1=f1s,
        per_concept_mi=mis,
        per_part_centroid_dist=per_part_dist,
        concept_probs=probs.numpy(),
        concept_logits=out["concept_logits"].numpy(),
        temperature=temperature.numpy(),
        class_labels=cache.class_labels.numpy(),
        concept_labels=labels.numpy(),
        concept_certainty=cache.concept_certainty.numpy(),
    )
    if args.calibration:
        thresholds = load_thresholds(args.calibration)
        arrays["concept_preds_calibrated"] = threshold_concepts(probs, thresholds).numpy()
        results["mean_concept_f1_tuned"] = float(
            np.nanmean(per_concept_f1_tuned(probs, labels, thresholds))
        )
        results["calibration_file"] = args.calibration

    # Test-time concept interventions on the trained classifier. Soft targets
    # (class-conditional mean probabilities) come from the train split.
    print("computing soft intervention targets from train split...")
    train_cache = experiment.load_cache(cfg, "train")
    train_probs = experiment.forward_split(model, train_cache, ["concept_probs"])["concept_probs"]
    soft_pos, soft_neg = compute_soft_targets(train_probs, train_cache.concept_labels)
    del train_cache, train_probs

    clf = model.classifier.cpu()
    logits, cert, cls = out["concept_logits"], cache.concept_certainty, cache.class_labels
    results["intervention_oracle"] = intervention_gap_oracle(clf, probs, labels, cert, cls)
    results["intervention_oracle_soft"] = intervention_gap_oracle(
        clf, probs, labels, cert, cls, soft_pos=soft_pos, soft_neg=soft_neg)
    results["intervention_random"] = intervention_gap_random(clf, probs, cls)
    results["intervention_topk_uncertain"] = intervention_gap_topk_uncertain(
        clf, logits, temperature, probs, labels, cls, k=32)
    results["intervention_oracle_threshold_sweep"] = intervention_oracle_threshold_sweep(
        clf, probs, labels, cert, cls, soft_pos=soft_pos, soft_neg=soft_neg)
    results["intervention_topk_sweep"] = intervention_topk_sweep(
        clf, logits, temperature, probs, labels, cls)
    results["intervention_by_part"] = intervention_gap_by_part(
        clf, probs, labels, cert, cls,
        concept_to_part=model.heads.concept_to_part.cpu(),
        num_parts=model.num_parts,
        part_names=list(MERGED_PART_NAMES),
    )

    print("computing intervention curves...")
    binary = intervention_curve(clf, probs, labels, logits, temperature, cls)
    soft = intervention_curve(clf, probs, labels, logits, temperature, cls,
                              soft_pos=soft_pos, soft_neg=soft_neg)
    curves = {}
    for policy in binary:
        curves[f"{policy}_k_values"] = np.array(binary[policy]["k_values"])
        curves[f"{policy}_binary_accuracies"] = np.array(binary[policy]["accuracies"])
        curves[f"{policy}_soft_accuracies"] = np.array(soft[policy]["accuracies"])

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    np.savez(f"{stem}_arrays.npz", **arrays)
    np.savez(f"{stem}_intervention_curves.npz", **curves)
    print(f"top1={results['top1_acc']:.4f}  auc={results['mean_concept_auc']:.4f}  "
          f"pointing={results['pointing_argmax_acc']:.4f}  "
          f"dist={results['pointing_centroid_dist_mean']:.3f}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
