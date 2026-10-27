#!/usr/bin/env python3
"""Post-hoc calibration: per-concept decision thresholds.

Fits one threshold per concept on the validation split (sweeping
[0.05, 0.95] for best F1) and reports test F1 at the default 0.5 threshold
and at the tuned thresholds. The test split is never used for fitting.

CUB concept labels are sparse (most concepts are negative most of the time),
so the useful correction is to raise the decision threshold rather than to
rescale probabilities. Global temperature scaling was tried and made ECE
worse for exactly this reason.

Usage::

    python scripts/calibrate.py --run-dir outputs/boxfree_prior_kp/seed0

Writes ``<run-dir>/calibration.json``, which ``evaluate.py --calibration`` and
``visualize_grounding.py --calibration`` accept.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from tabulate import tabulate

from pfcbm import experiment
from pfcbm.evaluation.concept_metrics import (
    fit_per_concept_thresholds,
    mean_concept_auc,
    per_concept_ece,
    per_concept_f1,
    per_concept_f1_tuned,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", help="training output directory (holds config.yaml)")
    p.add_argument("--config", help="packaged config name, when there is no run directory")
    p.add_argument("--checkpoint", help="default: <run-dir>/best.pt")
    p.add_argument("--output", help="default: <run-dir>/calibration.json")
    p.add_argument("overrides", nargs="*", help="config overrides, key=value")
    args = p.parse_args()

    cfg = experiment.resolve_config(args.run_dir, args.config, args.overrides)
    checkpoint = args.checkpoint or os.path.join(args.run_dir, "best.pt")
    output = args.output or os.path.join(args.run_dir or ".", "calibration.json")
    model = experiment.load_model(cfg, checkpoint)

    def probs_and_labels(split: str):
        cache = experiment.load_cache(cfg, split)
        probs = experiment.forward_split(model, cache, ["concept_probs"])["concept_probs"]
        return probs, cache.concept_labels

    val_probs, val_labels = probs_and_labels("val")
    thresholds = fit_per_concept_thresholds(val_probs, val_labels)
    n_moved = int((thresholds != 0.5).sum())
    print(f"thresholds: min={thresholds.min():.3f}  median={np.median(thresholds):.3f}  "
          f"max={thresholds.max():.3f}  ({n_moved}/{len(thresholds)} moved from 0.5)")

    probs, labels = probs_and_labels("test")
    auc = mean_concept_auc(probs, labels)
    ece = float(np.nanmean(per_concept_ece(probs, labels)))
    f1_base = float(np.nanmean(per_concept_f1(probs, labels, threshold=0.5)))
    f1_tuned = float(np.nanmean(per_concept_f1_tuned(probs, labels, thresholds)))
    print(tabulate(
        [["threshold 0.5", f"{auc:.4f}", f"{f1_base:.4f}", f"{ece:.4f}"],
         ["tuned thresholds", f"{auc:.4f}", f"{f1_tuned:.4f}", f"{ece:.4f}"]],
        headers=["test", "AUC", "F1", "ECE"], tablefmt="github",
    ))

    results = {
        "checkpoint": checkpoint,
        "thresholds": thresholds.tolist(),
        "n_thresholds_moved": n_moved,
        "threshold_distribution": {
            "min": float(thresholds.min()),
            "median": float(np.median(thresholds)),
            "max": float(thresholds.max()),
        },
        "baseline": {"mean_auc": auc, "mean_f1": f1_base, "mean_ece": ece},
        "tuned_thresholds": {"mean_auc": auc, "mean_f1": f1_tuned, "mean_ece": ece},
    }
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
