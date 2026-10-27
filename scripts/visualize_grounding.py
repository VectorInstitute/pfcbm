#!/usr/bin/env python3
"""Visualize PF-CBM spatial grounding on CUB images.

Uses the same crop and resize as feature caching, so overlays align with
patch tokens. Writes, per sample:

* ``*_gate.png``: soft foreground gate over the image
* ``*_parts.png``: the 12 part attention maps
* ``*_concepts.png``: top part-routed concepts by predicted probability, each
  over the attention map of the part that routes it, with the ground-truth
  keypoint (lime) and predicted centroid (cyan) marked
* ``*_combined.png``: parts grid and concept panel stacked

Usage::

    python scripts/visualize_grounding.py --run-dir outputs/boxfree_prior_kp/seed0 \
        --num-samples 12 dataset.root=/path/to/CUB_200_2011

The paper figures use ``--split val`` (the default) and sample order from
``--seed 0``; ``--indices`` renders specific images instead.
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import resize

from pfcbm import experiment
from pfcbm.data.cub200 import CUB200Dataset
from pfcbm.data.symmetric_kp import MERGED_PART_NAMES, merge_symmetric_keypoints
from pfcbm.evaluation.concept_metrics import load_thresholds
from pfcbm.utils.vis import (
    attention_to_heatmap,
    overlay_attention,
    parts_grid,
    patch_rc_to_pixel_xy,
    save_combined_grounding_figure,
    save_concept_grounding_panel,
)


def _crop_resize_pil(
    img: Image.Image,
    bbox: tuple[float, float, float, float],
    bbox_crop: bool,
    pad: float,
    resolution: int,
) -> Image.Image:
    if bbox_crop:
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        x1 = max(0.0, x1 - w * pad)
        y1 = max(0.0, y1 - h * pad)
        x2 = min(float(img.width), x2 + w * pad)
        y2 = min(float(img.height), y2 + h * pad)
        img = img.crop((x1, y1, x2, y2))
    img = img.convert("RGB")
    return resize(img, [resolution, resolution], antialias=True)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="training output directory (holds config.yaml)")
    p.add_argument("--checkpoint", help="default: <run-dir>/best.pt")
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--seed", type=int, default=0, help="sample order")
    p.add_argument("--num-samples", type=int, default=8)
    p.add_argument("--indices", type=int, nargs="+", help="render these split indices instead")
    p.add_argument("--top-concepts", type=int, default=9,
                   help="part-routed concepts with highest predicted probability per panel")
    p.add_argument("--out-dir", help="default: <run-dir>/grounding_<split>")
    p.add_argument("--calibration", help="calibration.json from calibrate.py; replaces 0.5 thresholds")
    p.add_argument("--no-combined", dest="write_combined", action="store_false")
    p.add_argument("overrides", nargs="*", help="config overrides; dataset.root=... is required")
    args = p.parse_args()

    cfg = experiment.resolve_config(args.run_dir, None, args.overrides)
    model = experiment.load_model(cfg, args.checkpoint or os.path.join(args.run_dir, "best.pt"))
    device = next(model.parameters()).device
    cache = experiment.load_cache(cfg, args.split)
    meta = cache.meta
    patch_grid = int(meta.resolution // meta.patch_size)
    ds = CUB200Dataset(str(cfg.dataset.root), split=args.split)
    n = len(ds)
    if cache.features.shape[0] != n:
        raise RuntimeError(f"dataset has {n} images but the cache has {cache.features.shape[0]}")
    subset = experiment.concept_indices(cfg)
    concept_names = ds.concept_names if subset is None else [ds.concept_names[i] for i in subset]

    thresholds: np.ndarray | None = None
    if args.calibration is not None:
        thresholds = load_thresholds(args.calibration)
        print(f"Loaded calibrated thresholds from {args.calibration} "
              f"(median={float(np.median(thresholds)):.3f})")

    out_root = Path(args.out_dir or os.path.join(args.run_dir, f"grounding_{args.split}"))
    out_root.mkdir(parents=True, exist_ok=True)

    if args.indices:
        idxs = args.indices
    else:
        idxs = list(range(n))
        random.Random(args.seed).shuffle(idxs)
        idxs = idxs[: min(args.num_samples, n)]

    for j, i in enumerate(idxs):
        img_pil = ds.get_image(i)
        bbox = ds.get_bbox(i)
        disp = _crop_resize_pil(img_pil, bbox, bool(meta.bbox_crop), float(meta.pad), meta.resolution)
        feats = cache.features[i : i + 1].to(device, dtype=torch.float32)
        gt_cls = int(cache.class_labels[i].item())
        raw_kp = cache.keypoints[i : i + 1].to(device)
        merged_kp = merge_symmetric_keypoints(raw_kp)[0]

        out = model(feats)
        gate = out["gate"][0]
        attn = out["attn"][0]
        centroids = out["centroids"][0]
        probs = out["concept_probs"][0]
        pred_cls = int(out["class_logits"][0].argmax().item())

        stem = f"{args.split}_{j:02d}_idx{i}_pred{pred_cls}_gt{gt_cls}"

        gate_hm = attention_to_heatmap(gate, patch_grid)
        overlay_attention(
            disp,
            gate_hm,
            title="Soft foreground gate",
            save_path=str(out_root / f"{stem}_gate.png"),
        )
        parts_grid(
            disp,
            attn,
            MERGED_PART_NAMES,
            patch_grid,
            save_path=str(out_root / f"{stem}_parts.png"),
        )

        gmask = model.heads.global_mask
        ctp = model.heads.concept_to_part
        routable = (~gmask).nonzero(as_tuple=True)[0]
        if routable.numel() == 0:
            continue
        sub_probs = probs[routable]
        k = min(args.top_concepts, routable.numel())
        top_rel = torch.topk(sub_probs, k=k).indices
        top_c = routable[top_rel]

        entries: list[dict] = []
        res = meta.resolution
        for c in top_c.tolist():
            pname = MERGED_PART_NAMES[int(ctp[c].item())]
            short = concept_names[c][:56] + ("…" if len(concept_names[c]) > 56 else "")
            pprob = float(probs[c].item())
            pi = int(ctp[c].item())
            arow = attn[pi]
            gt = int(cache.concept_labels[i, c].item())
            tau = float(thresholds[c]) if thresholds is not None else 0.5
            pred = int(pprob >= tau)
            markers: list[tuple[float, float, str]] = []
            # GT merged keypoint for this part (if visible)
            mk = merged_kp[pi]
            if float(mk[2].item()) > 0.5:
                x, y = patch_rc_to_pixel_xy(
                    float(mk[0].item()), float(mk[1].item()),
                    resolution=res, patch_grid=patch_grid,
                )
                markers.append((x, y, "lime"))
            # Predicted centroid (same part)
            cx, cy = patch_rc_to_pixel_xy(
                float(centroids[pi, 0].item()),
                float(centroids[pi, 1].item()),
                resolution=res, patch_grid=patch_grid,
            )
            markers.append((cx, cy, "cyan"))
            tau_str = f" τ={tau:.2f}" if thresholds is not None else ""
            entries.append(
                {
                    "title": f"#{c} {pname}  p={pprob:.2f} pred={pred} gt={gt}{tau_str}\n{short}",
                    "attn": arow,
                    "markers": markers,
                }
            )

        save_concept_grounding_panel(
            disp,
            entries,
            patch_grid,
            str(out_root / f"{stem}_concepts.png"),
            resolution=meta.resolution,
            ncols=3,
        )

        if args.write_combined:
            cls_name, pred_name = ds.class_names[gt_cls], ds.class_names[pred_cls]
            save_combined_grounding_figure(
                disp,
                attn,
                MERGED_PART_NAMES,
                entries,
                patch_grid,
                str(out_root / f"{stem}_combined.png"),
                gt_label=cls_name,
                pred_label=pred_name,
            )

    print(f"Wrote {len(idxs)} sample bundles under {out_root.resolve()}")


if __name__ == "__main__":
    main()
