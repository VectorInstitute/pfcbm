#!/usr/bin/env python3
"""Plot the annotation-budget sweep (paper Figure 2a).

The budget is the fraction of training images whose keypoints supervise the
centroid alignment loss; the same subset seeds the Gaussian prior means.
Budget 0 is the alignment-off model. Reads the ``budget`` table from
``consolidate.py``'s ``summary.json`` (three-seed means with ±1 std bars).

Usage::

    python analysis/plot_budget.py --summary results/summary.json --out results/budget.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

BLUE = "#2166ac"
ORANGE = "#d6604d"
PANELS = [  # (result key, y label, is percentage)
    ("top1_acc", "Top-1 accuracy (%)", True),
    ("pointing_argmax_acc", "Pointing accuracy (%)", True),
    ("mean_concept_auc", "Mean concept AUC", False),
    ("pointing_centroid_dist_mean", "Centroid distance (patches)", False),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    p.add_argument("--out", type=Path, default=Path("results/alignment_budget.png"),
                   help="output image; a .pdf is written alongside")
    args = p.parse_args()

    rows = sorted(json.loads(args.summary.read_text())["budget"], key=lambda r: float(r["label"]))
    labels = [f"{float(r['label']) * 100:g}%" for r in rows]
    x = np.arange(len(rows))
    mark = labels.index("5%")

    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.5))
    fig.subplots_adjust(hspace=0.45, wspace=0.38)
    for ax, (key, ylabel, pct) in zip(axes.flat, PANELS):
        mean = np.array([r[key]["mean"] for r in rows], dtype=float)
        std = np.array([r[key]["std"] for r in rows], dtype=float)
        ax.errorbar(x, mean, yerr=std, fmt="o-", color=BLUE, capsize=3,
                    capthick=0.8, linewidth=1.4, markersize=5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("Annotation budget (fraction of images)", labelpad=4)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f" if pct else "%.3f"))
        ax.tick_params(axis="both", which="both", length=3)
        ax.axvline(x=mark, color=ORANGE, linewidth=0.8, linestyle="--", alpha=0.6)
    lo, hi = axes[0, 1].get_ylim()
    axes[0, 1].text(mark, lo + 0.1 * (hi - lo), "f=5%", color=ORANGE,
                    fontsize=7.5, ha="center", va="bottom")
    fig.suptitle("Annotation-budget sweep (box-free spatial prior): test-set metrics "
                 "(CUB-200, 3 seeds)", fontsize=11, y=1.01)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.out, args.out.with_suffix(".pdf")):
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
