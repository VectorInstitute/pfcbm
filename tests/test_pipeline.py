"""Config composition and an end-to-end training smoke test on synthetic data."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import pytest
import torch

from pfcbm import experiment
from pfcbm.data.cache import CacheMeta, SplitCache
from pfcbm.training.trainer import (
    Stage1Config,
    Stage2Config,
    Stage2SequentialConfig,
    Trainer,
    TrainerConfig,
    compute_mean_keypoints,
    select_annotated_indices,
)

CONFIGS = sorted(
    p.stem for p in Path(str(resources.files("pfcbm.configs"))).glob("*.yaml") if p.stem != "base"
)
MANIFESTS = sorted(Path(__file__).resolve().parents[1].glob("experiments/manifests/*.tsv"))


@pytest.mark.parametrize("name", CONFIGS)
def test_config_composes_and_builds(name: str) -> None:
    cfg = experiment.load_config(name)
    assert cfg.name == name
    model = experiment.build_model(cfg, mean_keypoints=torch.full((12, 2), 16.0))
    assert model.num_attributes == cfg.model.num_attributes


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda p: p.stem)
def test_manifest_rows_resolve(manifest: Path) -> None:
    for line in manifest.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            fields = line.split("\t")
            assert fields[1] in CONFIGS, f"{manifest.name}: unknown config {fields[1]!r}"


def _synthetic_cache(n: int, grid: int = 32, dim: int = 768, seed: int = 0) -> SplitCache:
    g = torch.Generator().manual_seed(seed)
    kp = torch.rand(n, 15, 3, generator=g) * (grid - 1)
    kp[..., 2] = 1.0
    return SplitCache(
        features=torch.randn(n, grid * grid, dim, generator=g).half(),
        bbox_masks=torch.rand(n, grid * grid, generator=g) > 0.5,
        concept_labels=(torch.rand(n, 312, generator=g) > 0.8).to(torch.int8),
        concept_certainty=torch.randint(0, 5, (n, 312), generator=g).to(torch.int8),
        class_labels=torch.randint(0, 200, (n,), generator=g),
        keypoints=kp,
        image_ids=torch.arange(n),
        meta=CacheMeta(
            backbone="synthetic", resolution=grid * 16, patch_size=16, num_patches=grid * grid,
            feat_dim=dim, bbox_crop=False, pad=0.1, num_concepts=312, num_classes=200,
            dataset_name="cub200",
        ),
    )


@pytest.mark.parametrize("mode", ["joint", "sequential"])
def test_two_stage_training_smoke(tmp_path: Path, mode: str) -> None:
    cfg = experiment.load_config("boxfree_prior_kp", [f"trainer.mode={mode}"])
    train, val = _synthetic_cache(16), _synthetic_cache(8, seed=1)
    annotated = select_annotated_indices(16, 0.5, seed=0)
    model = experiment.build_model(cfg, mean_keypoints=compute_mean_keypoints(train, annotated))
    trainer_cfg = TrainerConfig(
        mode=mode, batch_size=8, fg_target="pca_prior", alignment_fraction=0.5,
        pca_prior=experiment.pca_prior_config(cfg),
        stage1=Stage1Config(epochs=1), stage2=Stage2Config(epochs=1),
        stage2_seq=Stage2SequentialConfig(epochs=1),
    )
    Trainer(model, train, val, trainer_cfg, str(tmp_path), torch.device("cpu"),
            annotated_indices=annotated).fit()
    for name in ("stage1.pt", "best.pt", "final.pt", "metrics.jsonl"):
        assert (tmp_path / name).exists()
    reloaded = experiment.build_model(cfg)
    reloaded.load_state_dict(torch.load(tmp_path / "final.pt", weights_only=True)["state_dict"])
