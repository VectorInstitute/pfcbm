#!/usr/bin/env python3
"""Align pseudo-keypoint prototype indices to canonical CUB part names."""

from __future__ import annotations

import argparse
import json
import os

import torch
from omegaconf import OmegaConf

from pfcbm.data.cache import cache_dir, cache_key, load_split
from pfcbm.data.pseudo_keypoints import (
    apply_prototype_permutation,
    hungarian_prototype_to_part,
    permute_prototypes,
)
from pfcbm.data.symmetric_kp import MERGED_PART_NAMES, merge_symmetric_keypoints


def _load_cfg(path: str):
    def _compose(cfg_path: str):
        cfg = OmegaConf.load(cfg_path)
        merged = OmegaConf.create()
        defaults = cfg.get("defaults", [])
        cfg_dir = os.path.dirname(cfg_path)
        for entry in defaults:
            if entry == "_self_":
                continue
            if not isinstance(entry, str):
                raise ValueError(
                    f"unsupported defaults entry {entry!r} in {cfg_path}"
                )
            child_path = os.path.join(cfg_dir, f"{entry}.yaml")
            merged = OmegaConf.merge(merged, _compose(child_path))
        return OmegaConf.merge(merged, cfg)

    return _compose(path)


def _resolve_cache_dir(cfg) -> str:
    key = cache_key(
        cfg.cache.backbone,
        int(cfg.cache.resolution),
        bool(cfg.cache.bbox_crop),
        cfg.dataset.name,
    )
    return cache_dir(cfg.cache.root, key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Pseudo-keypoint splits to rewrite with the canonical part order.",
    )
    args = parser.parse_args()

    cfg = _load_cfg(args.config)
    directory = _resolve_cache_dir(cfg)
    train_cache = load_split(directory, "train")
    if train_cache.pseudo_keypoints is None:
        raise FileNotFoundError(
            "train pseudo-keypoints missing; run scripts/build_pseudo_keypoints.py first"
        )
    merged_gt = merge_symmetric_keypoints(train_cache.keypoints)
    permutation, mean_dist, visibility = hungarian_prototype_to_part(
        train_cache.pseudo_keypoints, merged_gt
    )

    for split in args.splits:
        cache = load_split(directory, split)
        if cache.pseudo_keypoints is None:
            raise FileNotFoundError(
                f"{split} pseudo-keypoints missing; run build_pseudo_keypoints.py first"
            )
        aligned = apply_prototype_permutation(cache.pseudo_keypoints, permutation)
        out_path = os.path.join(directory, f"{split}_pseudo_keypoints.pt")
        torch.save(aligned.cpu(), out_path)
        print(f"rewrote {out_path}", flush=True)

    proto_path = os.path.join(directory, "pseudo_keypoint_prototypes.pt")
    if os.path.exists(proto_path):
        prototypes = torch.load(proto_path, map_location="cpu", weights_only=True)
        torch.save(permute_prototypes(prototypes, permutation), proto_path)
        print(f"rewrote {proto_path}", flush=True)

    mapping = []
    for part_idx, part_name in enumerate(MERGED_PART_NAMES):
        proto_idx = int(permutation[part_idx].item())
        mapping.append(
            {
                "part_idx": part_idx,
                "part_name": part_name,
                "prototype_idx": proto_idx,
                "mean_patch_distance": float(mean_dist[proto_idx, part_idx].item()),
                "joint_visibility_count": int(visibility[proto_idx, part_idx].item()),
            }
        )
    report = {
        "permutation": permutation.tolist(),
        "mapping": mapping,
    }
    report_path = os.path.join(directory, "pseudo_kp_part_mapping.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
