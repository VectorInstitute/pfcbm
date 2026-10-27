#!/usr/bin/env python3
"""Part attention for one image across the annotation budget (paper appendix).

Rows are a subset of parts and columns are the eight budgets, from alignment
off (0%) to full keypoint alignment (100%), each using the seed-0 model of
that budget. Column headers carry the three-seed pointing accuracy from
``consolidate.py``'s ``summary.json``.

Usage::

    python analysis/visualize_budget_grid.py --outputs outputs --summary results/summary.json \\
        --index 380 dataset.root=/path/to/CUB_200_2011
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.transforms.functional import resize

from pfcbm import experiment
from pfcbm.data.cub200 import CUB200Dataset
from pfcbm.data.symmetric_kp import PART_NAME_TO_IDX
from pfcbm.utils.vis import _attention_rgba

DEFAULT_PARTS = ["beak", "eye", "crown", "wing", "belly", "tail"]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--index", type=int, default=380, help="split index of the image (paper: val 380)")
    p.add_argument("--parts", nargs="+", default=DEFAULT_PARTS)
    p.add_argument("--out", type=Path, default=Path("results/alignment_budget_parts_grid.png"),
                   help="output image; a .pdf is written alongside")
    p.add_argument("overrides", nargs="*", help="config overrides; dataset.root=... is required")
    args = p.parse_args()

    budget = json.loads(args.summary.read_text())["budget"]
    budget.sort(key=lambda r: float(r["label"]))
    run_dirs = [args.outputs / r["run"] / "seed0" for r in budget]

    cfg = experiment.resolve_config(str(run_dirs[0]), None, args.overrides)
    cache = experiment.load_cache(cfg, args.split)
    meta = cache.meta
    patch_grid = int(meta.resolution // meta.patch_size)
    ds = CUB200Dataset(str(cfg.dataset.root), split=args.split)
    # The box-free cache is uncropped, so the full image lines up with the patches.
    disp = resize(ds.get_image(args.index).convert("RGB"),
                  [meta.resolution, meta.resolution], antialias=True)
    feats = cache.features[args.index:args.index + 1].float()
    n_train = len(experiment.load_cache(cfg, "train").keypoints)

    fig, axes = plt.subplots(len(args.parts), len(budget),
                             figsize=(2.0 * len(budget), 2.0 * len(args.parts)))
    axes = np.atleast_2d(axes)
    for col, (row, run_dir) in enumerate(zip(budget, run_dirs)):
        run_cfg = experiment.load_run_config(str(run_dir))
        model = experiment.load_model(run_cfg, os.path.join(run_dir, "best.pt"), torch.device("cpu"))
        attn = model(feats)["attn"][0]
        frac = float(row["label"])
        aligned = frac > 0 and run_cfg.trainer.stage2.alignment > 0
        n_imgs = max(1, int(n_train * frac)) if aligned else 0
        axes[0, col].set_title(f"{frac * 100:g}%\n({n_imgs} img, "
                               f"{row['pointing_argmax_acc']['mean']:.1f}% pt)", fontsize=8)
        for r, name in enumerate(args.parts):
            heat = attn[PART_NAME_TO_IDX[name]].numpy().reshape(patch_grid, patch_grid)
            heat = cv2.resize(heat, (disp.width, disp.height), interpolation=cv2.INTER_LINEAR)
            ax = axes[r, col]
            ax.imshow(disp, alpha=0.75)
            ax.imshow(_attention_rgba(heat))
            ax.axis("off")
            if col == 0:
                ax.text(-0.15, 0.5, name, transform=ax.transAxes, fontsize=10,
                        fontweight="bold", ha="right", va="center")

    fig.suptitle(f"Part attention vs. annotation budget ({args.split} idx {args.index}, "
                 "box-free spatial prior)", fontsize=11, y=1.01)
    fig.tight_layout(pad=0.4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path in (args.out, args.out.with_suffix(".pdf")):
        fig.savefig(path, bbox_inches="tight", dpi=150, facecolor="white")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
