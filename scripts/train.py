#!/usr/bin/env python3
"""Train PF-CBM on cached DINOv3 features.

Usage::

    python scripts/train.py --config-name boxfree_prior_kp seed=0
    python scripts/train.py --config-name boxfree_prior_kp seed=1 \\
        trainer.alignment_fraction=0.005 output_dir=outputs/budget/af0.005_seed1

Any config key can be overridden as ``key=value``. Features must already be
cached by ``scripts/extract_features.py``; the backbone is never run here.
The resolved config and a provenance record are written to ``output_dir``.
"""

from __future__ import annotations

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from pfcbm import experiment
from pfcbm.training.trainer import (
    Stage1Config,
    Stage2Config,
    Stage2SequentialConfig,
    Trainer,
    TrainerConfig,
    compute_mean_keypoints,
    select_annotated_indices,
)
from pfcbm.utils.seed import set_seed


@hydra.main(config_path="pkg://pfcbm.configs", config_name="boxfree_prior_kp", version_base=None)
def main(cfg: DictConfig) -> None:
    set_seed(int(cfg.seed))
    print(OmegaConf.to_yaml(cfg))
    experiment.write_run_record(cfg.output_dir, cfg)

    print(f"loading cache from {experiment.cache_directory(cfg)}")
    train_cache = experiment.load_cache(cfg, "train")
    val_cache = experiment.load_cache(cfg, "val")

    # Keypoint annotation budget. Below 1.0, a fixed per-seed subset of images
    # carries keypoints; the alignment loss is masked to that subset inside the
    # Trainer and the same subset seeds the prior means.
    tc = cfg.trainer
    n_train = len(train_cache.keypoints)
    annotated = None
    if float(tc.alignment_fraction) < 1.0:
        annotated = select_annotated_indices(n_train, float(tc.alignment_fraction), int(cfg.seed))
        print(f"alignment_fraction={float(tc.alignment_fraction):.4f}: "
              f"{len(annotated)}/{n_train} images carry keypoints", flush=True)

    mean_kp = None
    if bool(cfg.model.spatial_prior):
        mean_kp = compute_mean_keypoints(train_cache, indices=annotated)
        print(f"spatial prior means from {n_train if annotated is None else len(annotated)} "
              f"images, range [{mean_kp.min():.2f}, {mean_kp.max():.2f}]", flush=True)

    model = experiment.build_model(cfg, mean_keypoints=mean_kp)
    print(f"trainable parameters: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    trainer_cfg = TrainerConfig(
        mode=str(tc.mode),
        batch_size=int(tc.batch_size),
        num_workers=int(tc.num_workers),
        grad_clip=float(tc.grad_clip),
        log_every=int(tc.log_every),
        checkpoint_every=int(tc.checkpoint_every),
        fg_target=str(tc.fg_target),
        alignment_target=str(tc.alignment_target),
        alignment_fraction=float(tc.alignment_fraction),
        pca_prior=experiment.pca_prior_config(cfg),
        stage1=Stage1Config(**OmegaConf.to_container(tc.stage1)),
        stage2=Stage2Config(**OmegaConf.to_container(tc.stage2)),
        stage2_seq=Stage2SequentialConfig(**OmegaConf.to_container(tc.stage2_seq)),
    )
    Trainer(
        model=model,
        train_cache=train_cache,
        val_cache=val_cache,
        cfg=trainer_cfg,
        output_dir=cfg.output_dir,
        device=experiment.device(),
        use_wandb=bool(cfg.logging.use_wandb),
        run_name=f"{cfg.name}_seed{cfg.seed}",
        annotated_indices=annotated,
    ).fit()


if __name__ == "__main__":
    main()
