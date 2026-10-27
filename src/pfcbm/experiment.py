"""Shared plumbing for the command-line scripts.

Every script resolves its configuration, cache, and model through this module
so that configs compose identically everywhere (Hydra ``defaults`` plus
``key=value`` overrides) and no script carries its own copy of the logic.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Iterable, Optional

import torch
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf

from pfcbm.data.cache import SplitCache, cache_dir, cache_key, load_split
from pfcbm.data.concept_subsets import get_subset_indices
from pfcbm.data.factory import get_concept_part_map, get_part_name_to_idx
from pfcbm.models.pfcbm import PFCBM
from pfcbm.training.pca_prior import PcaPriorConfig

CONFIG_MODULE = "pfcbm.configs"
RUN_CONFIG = "config.yaml"


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
def load_config(name: str, overrides: Iterable[str] = ()) -> DictConfig:
    """Compose a packaged config by name, applying ``key=value`` overrides."""
    with initialize_config_module(CONFIG_MODULE, version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def load_run_config(run_dir: str) -> DictConfig:
    """Load the resolved config that ``train.py`` saved into a run directory."""
    return OmegaConf.load(os.path.join(run_dir, RUN_CONFIG))


def resolve_config(
    run_dir: Optional[str], config: Optional[str], overrides: Iterable[str] = ()
) -> DictConfig:
    """Config from a run directory if given, else from a packaged config name."""
    if run_dir is not None:
        cfg = load_run_config(run_dir)
        if overrides:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
        return cfg
    if config is None:
        raise ValueError("pass either --run-dir or --config")
    return load_config(config, overrides)


def pca_prior_config(cfg: DictConfig) -> PcaPriorConfig:
    return PcaPriorConfig(**OmegaConf.to_container(cfg.trainer.pca_prior, resolve=True))


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
def cache_directory(cfg: DictConfig) -> str:
    key = cache_key(
        str(cfg.cache.backbone), int(cfg.cache.resolution),
        bool(cfg.cache.bbox_crop), str(cfg.dataset.name),
    )
    return cache_dir(str(cfg.cache.root), key)


def concept_indices(cfg: DictConfig) -> Optional[list[int]]:
    """Indices of the configured concept subset, or None for all concepts."""
    subset = OmegaConf.select(cfg, "dataset.concept_subset", default=None)
    return None if subset is None else get_subset_indices(str(subset))


def load_cache(cfg: DictConfig, split: str) -> SplitCache:
    return load_split(
        cache_directory(cfg), split,
        concept_indices=concept_indices(cfg),
        pseudo_keypoints_tag=OmegaConf.select(cfg, "trainer.pseudo_keypoints.tag"),
    )


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------
def build_concept_to_part(
    dataset_name: str, num_concepts: int, indices: Optional[list[int]] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concept-to-part index tensor and global-concept mask.

    With ``indices``, position ``i`` corresponds to original attribute
    ``indices[i]``.
    """
    full = get_concept_part_map(dataset_name)
    part_idx = get_part_name_to_idx(dataset_name)
    mapping = full if indices is None else {i: full[o] for i, o in enumerate(indices)}
    if len(mapping) != num_concepts:
        raise ValueError(f"concept map has {len(mapping)} entries, model expects {num_concepts}")
    concept_to_part = torch.full((num_concepts,), -1, dtype=torch.long)
    global_mask = torch.zeros(num_concepts, dtype=torch.bool)
    for c, part in mapping.items():
        if part is None:
            global_mask[c] = True
        else:
            concept_to_part[c] = part_idx[part]
    return concept_to_part, global_mask


def build_model(cfg: DictConfig, mean_keypoints: Optional[torch.Tensor] = None) -> PFCBM:
    m = cfg.model
    concept_to_part, global_mask = build_concept_to_part(
        str(cfg.dataset.name), int(m.num_attributes), concept_indices(cfg)
    )
    spatial_prior = bool(m.spatial_prior)
    return PFCBM(
        feat_dim=int(m.feat_dim),
        num_attributes=int(m.num_attributes),
        num_classes=int(m.num_classes),
        num_parts=int(m.num_parts),
        concept_to_part=concept_to_part,
        global_concept_mask=global_mask,
        d_attn=int(m.d_attn),
        gate_hidden=int(m.gate_hidden),
        patch_grid=int(m.patch_grid),
        spatial_prior=spatial_prior,
        mean_keypoints=mean_keypoints if spatial_prior else None,
        num_global_tokens=int(m.num_global_tokens),
        prior_sigma_init=float(m.prior_sigma_init),
    )


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(cfg: DictConfig, checkpoint: str, dev: Optional[torch.device] = None) -> PFCBM:
    """Build the configured model and load trained weights (strict)."""
    model = build_model(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"])
    return model.eval().to(dev or device())


@torch.no_grad()
def forward_split(
    model: PFCBM, cache: SplitCache, keys: Iterable[str], batch_size: int = 512
) -> dict[str, torch.Tensor]:
    """Run the model over a split in batches; return ``keys`` concatenated on CPU."""
    dev = next(model.parameters()).device
    keys = list(keys)
    chunks: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    for start in range(0, cache.features.shape[0], batch_size):
        out = model(cache.features[start:start + batch_size].float().to(dev))
        for k in keys:
            chunks[k].append(out[k].cpu())
    return {k: torch.cat(v) for k, v in chunks.items()}


# ------------------------------------------------------------------
# Provenance
# ------------------------------------------------------------------
def _git(*args: str) -> Optional[str]:
    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_run_record(output_dir: str, cfg: DictConfig) -> None:
    """Save the resolved config and a provenance record next to the checkpoints."""
    os.makedirs(output_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(output_dir, RUN_CONFIG), resolve=True)
    meta_path = os.path.join(cache_directory(cfg), "meta.json")
    with open(meta_path) as f:
        cache_meta = json.load(f)
    record = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "cache_meta": cache_meta,
    }
    with open(os.path.join(output_dir, "provenance.json"), "w") as f:
        json.dump(record, f, indent=2)
