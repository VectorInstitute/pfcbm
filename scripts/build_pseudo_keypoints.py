#!/usr/bin/env python3
"""Build pseudo-keypoints from cached patch features.

Fits a bank of k-means part prototypes on foreground-weighted train patches,
assigns every patch of every image to a prototype, and takes the weighted
centroid per prototype as that image's pseudo-keypoint. Prototypes are then
relabeled to the 12 named CUB parts by Hungarian matching against the
training keypoints, so slot ``k`` lines up with part query ``k``.

Usage::

    python scripts/build_pseudo_keypoints.py --config boxfree_pseudokp
    python scripts/build_pseudo_keypoints.py --config boxfree_tight_pseudokp

Outputs go into the cache directory, tagged by ``trainer.pseudo_keypoints.tag``
so variants built from different foreground priors never collide:
``{split}_pseudo_keypoints_{tag}.pt``, ``pseudo_keypoint_prototypes_{tag}.pt``,
and ``pseudo_keypoints_{tag}.json`` (settings plus the part mapping).
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from omegaconf import OmegaConf

from pfcbm import experiment
from pfcbm.data.cache import load_split, pseudo_keypoints_path
from pfcbm.data.pseudo_keypoints import (
    PseudoKeypointConfig,
    apply_prototype_permutation,
    assign_and_centroid,
    fit_global_prototypes,
    hungarian_prototype_to_part,
    permute_prototypes,
)
from pfcbm.data.symmetric_kp import MERGED_PART_NAMES, merge_symmetric_keypoints
from pfcbm.training.pca_prior import PcaForegroundPrior


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="packaged config name with a pseudo-keypoint tag")
    p.add_argument("overrides", nargs="*", help="config overrides, key=value")
    args = p.parse_args()

    cfg = experiment.load_config(args.config, args.overrides)
    pk = cfg.trainer.pseudo_keypoints
    if pk.tag is None:
        raise ValueError(f"config {args.config!r} sets no trainer.pseudo_keypoints.tag")
    tag = str(pk.tag)
    directory = experiment.cache_directory(cfg)
    print(f"loading cache from {directory}")
    train = load_split(directory, "train")
    patch_grid = int(round(train.meta.num_patches ** 0.5))

    # Weight patches by the same foreground target the gate is trained on.
    if cfg.trainer.fg_target == "pca_prior":
        print("fitting PCA foreground prior on train split", flush=True)
        estimator = PcaForegroundPrior(patch_grid, experiment.pca_prior_config(cfg)).fit(train.features)
        weights_for = estimator.transform
    else:
        weights_for = None

    pseudo_cfg = PseudoKeypointConfig(**{
        k: v for k, v in OmegaConf.to_container(pk, resolve=True).items() if k != "tag"
    })
    print("fitting pseudo-part prototypes", flush=True)
    train_weights = weights_for(train.features) if weights_for else train.bbox_masks.float()
    prototypes = fit_global_prototypes(
        train.features, num_parts=int(cfg.model.num_parts), cfg=pseudo_cfg, weights=train_weights,
    )

    pseudo = {}
    for split in ("train", "val", "test"):
        cache = train if split == "train" else load_split(directory, split)
        weights = train_weights if split == "train" else (
            weights_for(cache.features) if weights_for else cache.bbox_masks.float())
        pseudo[split] = assign_and_centroid(
            cache.features, prototypes, patch_grid=patch_grid, weights=weights,
            eps=pseudo_cfg.eps, batch_size=pseudo_cfg.assign_batch_size,
        ).cpu()
        print(f"assigned {split}", flush=True)

    # Relabel prototype slots to named parts using the training keypoints.
    permutation, mean_dist, visibility = hungarian_prototype_to_part(
        pseudo["train"], merge_symmetric_keypoints(train.keypoints)
    )
    for split, kp in pseudo.items():
        path = pseudo_keypoints_path(directory, split, tag)
        torch.save(apply_prototype_permutation(kp, permutation), path)
        print(f"wrote {path}")
    torch.save(permute_prototypes(prototypes.cpu(), permutation),
               os.path.join(directory, f"pseudo_keypoint_prototypes_{tag}.pt"))

    mapping = [
        {
            "part_name": name,
            "prototype_idx": int(permutation[i]),
            "mean_patch_distance": float(mean_dist[int(permutation[i]), i]),
            "joint_visibility_count": int(visibility[int(permutation[i]), i]),
        }
        for i, name in enumerate(MERGED_PART_NAMES)
    ]
    record = {
        "config": args.config,
        "fg_target": str(cfg.trainer.fg_target),
        "pca_prior": OmegaConf.to_container(cfg.trainer.pca_prior, resolve=True),
        "pseudo_keypoints": OmegaConf.to_container(pk, resolve=True),
        "part_mapping": mapping,
    }
    record_path = os.path.join(directory, f"pseudo_keypoints_{tag}.json")
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {record_path}")


if __name__ == "__main__":
    main()
