#!/usr/bin/env python3
"""One-time DINOv3 patch-feature extraction into the on-disk cache.

Usage (one cache per foreground setting; the paper uses both)::

    python scripts/extract_features.py --config box_kp dataset.root=/path/to/CUB_200_2011
    python scripts/extract_features.py --config boxfree_kp dataset.root=/path/to/CUB_200_2011

Backbone, revision, resolution, and cropping come from the config's
``cache`` block, so the cache lands exactly where training looks for it.
For each split and image: optionally crop to the padded bird box, resize to
``resolution``, normalize, run DINOv3, keep the patch tokens (fp16, written to
a raw memmap), and store the box patch mask, concept labels and certainty,
class label, image id, and keypoints in float patch units.
"""

from __future__ import annotations

import argparse
import os
from typing import List

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import resize, to_tensor

from pfcbm import experiment
from pfcbm.data.cache import CacheMeta, bbox_patch_mask, keypoint_to_patch_space, save_meta
from pfcbm.data.factory import build_dataset
from pfcbm.models.backbone import DinoV3FeatureExtractor, load_dinov3, normalize_image


def _crop_resize(
    img: Image.Image,
    bbox: tuple[float, float, float, float],
    bbox_crop: bool,
    pad: float,
    resolution: int,
) -> torch.Tensor:
    if bbox_crop:
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        x1 = max(0.0, x1 - w * pad)
        y1 = max(0.0, y1 - h * pad)
        x2 = min(float(img.width), x2 + w * pad)
        y2 = min(float(img.height), y2 + h * pad)
        img = img.crop((x1, y1, x2, y2))
    t = to_tensor(img)  # [3, H, W] in [0, 1]
    t = resize(t, [resolution, resolution], antialias=True)
    return t


@torch.no_grad()
def extract_split(
    dataset,
    extractor: DinoV3FeatureExtractor,
    device: torch.device,
    resolution: int,
    bbox_crop: bool,
    pad: float,
    batch_size: int,
    output_dir: str = "",
    split: str = "",
) -> dict[str, torch.Tensor]:
    spec = extractor.spec
    patch_size = spec.patch_size
    num_patches = (resolution // patch_size) ** 2

    N = len(dataset)
    num_concepts = len(dataset.concept_names)
    num_kp = dataset.get_part_keypoints(0).shape[0]

    # Features are written directly to a memory-mapped numpy file so that
    # the full split never needs to reside in RAM simultaneously.
    feat_npy_path = os.path.join(output_dir, f"{split}_patch_features.npy")
    feats_mm = np.memmap(
        feat_npy_path, dtype=np.float16, mode="w+",
        shape=(N, num_patches, spec.feat_dim),
    )

    # Small tensors are fine in RAM.
    bbox_out = np.zeros((N, num_patches), dtype=bool)
    concept_lbl = np.zeros((N, num_concepts), dtype=np.int8)
    concept_cert = np.zeros((N, num_concepts), dtype=np.int8)
    class_lbl = np.zeros((N,), dtype=np.int64)
    kps_out = np.zeros((N, num_kp, 3), dtype=np.float32)
    img_ids = np.zeros((N,), dtype=np.int64)

    batch_imgs: List[torch.Tensor] = []
    batch_idx: List[int] = []

    for i in range(N):
        img = dataset.get_image(i)
        bbox = dataset.get_bbox(i)
        tensor = _crop_resize(img, bbox, bbox_crop, pad, resolution)
        batch_imgs.append(tensor)
        batch_idx.append(i)

        concept_lbl[i] = dataset.get_concept_labels(i)
        concept_cert[i] = dataset.get_concept_certainty(i)
        class_lbl[i] = dataset.get_class_label(i)
        img_ids[i] = dataset.get_image_id(i)
        kps_out[i] = keypoint_to_patch_space(
            dataset.get_part_keypoints(i),
            bbox=bbox,
            img_size=(img.width, img.height),
            resolution=resolution,
            patch_size=patch_size,
            bbox_crop=bbox_crop,
            pad=pad,
        )

        mask = bbox_patch_mask(
            bbox=bbox,
            img_size=(img.width, img.height),
            resolution=resolution,
            patch_size=patch_size,
            bbox_crop=bbox_crop,
            pad=pad,
        )
        bbox_out[i] = mask

        if len(batch_imgs) == batch_size or i == N - 1:
            images = torch.stack(batch_imgs, dim=0).to(device)
            images = normalize_image(images)
            feats = extractor(images)
            feats_mm[batch_idx] = feats.to(torch.float16).cpu().numpy()
            batch_imgs.clear()
            batch_idx.clear()
            if (i + 1) % (batch_size * 10) == 0:
                print(f"  extracted {i + 1} / {N}", flush=True)

    feats_mm.flush()
    del feats_mm

    # Return small tensors; features are already on disk as a .npy memmap.
    return {
        "bbox_masks": torch.from_numpy(bbox_out),
        "concept_labels": torch.from_numpy(concept_lbl),
        "concept_certainty": torch.from_numpy(concept_cert),
        "class_labels": torch.from_numpy(class_lbl),
        "keypoints": torch.from_numpy(kps_out),
        "image_ids": torch.from_numpy(img_ids),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="packaged config name (selects the cache)")
    p.add_argument("--pad", type=float, default=0.1, help="box padding fraction when cropping")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--hf-cache-dir", default=None, help="optional HuggingFace cache directory")
    p.add_argument("overrides", nargs="*", help="config overrides; dataset.root=... is required")
    args = p.parse_args()

    cfg = experiment.load_config(args.config, args.overrides)
    dataset_name, root = str(cfg.dataset.name), str(cfg.dataset.root)
    backbone, revision = str(cfg.cache.backbone), cfg.cache.get("revision")
    resolution, bbox_crop = int(cfg.cache.resolution), bool(cfg.cache.bbox_crop)

    device = experiment.device()
    model, spec = load_dinov3(backbone, revision=revision, cache_dir=args.hf_cache_dir)
    extractor = DinoV3FeatureExtractor(model.to(device), spec)
    if resolution % spec.patch_size != 0:
        raise ValueError(f"resolution {resolution} is not divisible by patch size {spec.patch_size}")

    directory = experiment.cache_directory(cfg)
    os.makedirs(directory, exist_ok=True)
    print(f"cache directory: {directory}")
    probe = build_dataset(dataset_name, root, "train")
    save_meta(directory, CacheMeta(
        backbone=backbone,
        resolution=resolution,
        patch_size=spec.patch_size,
        num_patches=(resolution // spec.patch_size) ** 2,
        feat_dim=spec.feat_dim,
        bbox_crop=bbox_crop,
        pad=args.pad,
        num_concepts=len(probe.concept_names),
        num_classes=len(probe.class_names),
        dataset_name=dataset_name,
        revision=revision,
    ))

    for split in args.splits:
        ds = build_dataset(dataset_name, root, split)
        print(f"[{split}] {len(ds)} images")
        out = extract_split(
            ds, extractor, device,
            resolution=resolution, bbox_crop=bbox_crop, pad=args.pad,
            batch_size=args.batch_size, output_dir=directory, split=split,
        )
        for name, tensor in out.items():
            torch.save(tensor, os.path.join(directory, f"{split}_{name}.pt"))
        print(f"[{split}] saved features and {', '.join(out)}")
    print("done.")


if __name__ == "__main__":
    main()
