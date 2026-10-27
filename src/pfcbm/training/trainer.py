"""Two-stage PF-CBM trainer over cached features.

Stage 1 trains the concept path (gate, part and global attention, attribute
heads) with no classification loss. Stage 2 then runs in one of two modes:

* ``joint``: fine-tune everything with the classifier, using a lower LR on
  the concept path than on the classifier and temperatures.
* ``sequential``: freeze the concept path and train only the classifier on
  the fixed concept probabilities (Koh et al., 2020).

The backbone never appears here. Keypoints are cached as 15 raw CUB points
in patch units and merged to the 12-part basis at load time.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from pfcbm.data.cache import SplitCache
from pfcbm.data.symmetric_kp import merge_symmetric_keypoints
from pfcbm.evaluation.accuracy import top_k_accuracy
from pfcbm.evaluation.concept_metrics import mean_concept_auc
from pfcbm.losses import CombinedLoss, LossWeights
from pfcbm.models.pfcbm import PFCBM
from pfcbm.training.pca_prior import PcaForegroundPrior, PcaPriorConfig
from pfcbm.utils.logging import RunLogger


@dataclass
class Stage1Config:
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.01
    concept: float = 1.0
    fg: float = 0.5
    alignment: float = 0.5
    entropy: float = 0.01


@dataclass
class Stage2Config:
    epochs: int = 90
    backbone_lr: float = 3e-5
    classifier_lr: float = 3e-4
    weight_decay: float = 0.01
    cls: float = 1.0
    concept: float = 1.0
    fg: float = 0.5
    alignment: float = 0.5
    entropy: float = 0.01


@dataclass
class Stage2SequentialConfig:
    epochs: int = 90
    lr: float = 3e-4
    weight_decay: float = 0.01
    cls: float = 1.0


@dataclass
class TrainerConfig:
    mode: str = "joint"  # one of: joint, sequential
    batch_size: int = 256
    num_workers: int = 0
    grad_clip: float = 1.0
    log_every: int = 10
    checkpoint_every: int = 10
    fg_target: str = "bbox"  # one of: bbox, pca_prior
    alignment_target: str = "merged_gt"  # one of: merged_gt, pseudo_keypoints
    # Fraction of training images whose keypoints supervise the alignment loss.
    # The concrete index set is passed to Trainer separately so the prior
    # means and the alignment loss provably share it.
    alignment_fraction: float = 1.0
    pca_prior: PcaPriorConfig = field(default_factory=PcaPriorConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    stage2_seq: Stage2SequentialConfig = field(default_factory=Stage2SequentialConfig)


def build_stage1(model: PFCBM, cfg: Stage1Config) -> tuple[AdamW, CombinedLoss]:
    optimizer = AdamW(
        list(model.stage1_parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    loss_fn = CombinedLoss(
        LossWeights(
            cls=0.0, concept=cfg.concept, fg=cfg.fg,
            alignment=cfg.alignment, entropy=cfg.entropy,
        )
    )
    return optimizer, loss_fn


def build_stage2(
    model: PFCBM, cfg: Stage2Config
) -> tuple[AdamW, CosineAnnealingLR, CombinedLoss]:
    optimizer = AdamW(
        [
            {"params": list(model.stage2_backbone_path()), "lr": cfg.backbone_lr},
            {"params": list(model.stage2_classifier_path()), "lr": cfg.classifier_lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    loss_fn = CombinedLoss(
        LossWeights(
            cls=cfg.cls, concept=cfg.concept, fg=cfg.fg,
            alignment=cfg.alignment, entropy=cfg.entropy,
        )
    )
    return optimizer, scheduler, loss_fn


def build_stage2_sequential(
    model: PFCBM, cfg: Stage2SequentialConfig
) -> tuple[AdamW, CosineAnnealingLR, CombinedLoss]:
    """Freeze the concept path and build a classifier-only optimizer."""
    for module in (model.gate, model.part_attn, model.global_attn, model.heads):
        for p in module.parameters():
            p.requires_grad_(False)
    optimizer = AdamW(
        list(model.classifier.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    loss_fn = CombinedLoss(
        LossWeights(cls=cfg.cls, concept=0.0, fg=0.0, alignment=0.0, entropy=0.0)
    )
    return optimizer, scheduler, loss_fn


def _make_loader(
    cache: SplitCache,
    fg_targets: torch.Tensor,
    alignment_targets: torch.Tensor,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    ds = TensorDataset(
        cache.features,
        fg_targets,
        alignment_targets,
        cache.concept_labels,
        cache.concept_certainty,
        cache.class_labels,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=True,
    )


def _run_batch(
    model: PFCBM,
    loss_fn: CombinedLoss,
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, Dict[str, float]]:
    feats, foreground_target, alignment_target, concept_lbl, concept_cert, class_lbl = [
        x.to(device, non_blocking=True) for x in batch
    ]
    out = model(feats.float())
    return loss_fn(
        class_logits=out["class_logits"],
        class_targets=class_lbl.long(),
        concept_logits=out["concept_logits"],
        temperature=out["temperature"],
        concept_targets=concept_lbl,
        concept_certainty=concept_cert,
        gate_logits=out["gate_logits"],
        foreground_target=foreground_target,
        centroids=out["centroids"],
        merged_keypoints=alignment_target,
        attn=out["attn"],
        global_attn=out.get("global_attn"),
    )


@torch.no_grad()
def evaluate_quick(
    model: PFCBM,
    cache: SplitCache,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, float]:
    """Per-epoch validation metrics: top-1, top-5, mean concept AUC.

    Iterates through a DataLoader on purpose. Creating a DataLoader iterator
    draws one value from the global RNG, which shifts the next epoch's shuffle
    order; the paper's runs were trained with that draw, so removing it would
    change every result after the first epoch.
    """
    model.eval()
    logits, probs = [], []
    for (feats,) in DataLoader(TensorDataset(cache.features), batch_size=batch_size):
        out = model(feats.to(device).float())
        logits.append(out["class_logits"].cpu())
        probs.append(out["concept_probs"].cpu())
    logits = torch.cat(logits)
    return {
        "top1": top_k_accuracy(logits, cache.class_labels, k=1),
        "top5": top_k_accuracy(logits, cache.class_labels, k=5),
        "mean_concept_auc": mean_concept_auc(torch.cat(probs), cache.concept_labels),
    }


def select_annotated_indices(
    n_train: int, fraction: float, seed: int
) -> torch.Tensor:
    """Deterministically choose which training images carry keypoint annotation.

    Uses a dedicated seeded generator (not the global RNG), so the subset
    depends only on ``(n_train, fraction, seed)``. ``fraction >= 1`` returns
    every index. The result is sorted.
    """
    if fraction >= 1.0:
        return torch.arange(n_train)
    k = max(1, int(n_train * fraction))
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(n_train, generator=g)[:k]
    return idx.sort().values


def compute_mean_keypoints(
    train_cache: SplitCache,
    indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-part mean keypoint position, ``[P, 2]`` (row, col) in patch units.

    Only visible keypoints contribute. ``indices`` restricts the average to an
    annotated subset. Parts with no visible annotation fall back to the grid
    centre.
    """
    patch_grid = int(round(int(train_cache.meta.num_patches) ** 0.5))
    merged = merge_symmetric_keypoints(train_cache.keypoints)  # [N, 12, 3]
    if indices is not None:
        merged = merged[indices]
    coords = merged[..., :2].float()
    visible = merged[..., 2] > 0.5

    vis_float = visible.float().unsqueeze(-1)
    sum_coords = (coords * vis_float).sum(dim=0)
    count = visible.float().sum(dim=0).unsqueeze(-1)
    fallback = torch.full((1, 2), patch_grid / 2.0)
    return torch.where(count > 0, sum_coords / count.clamp(min=1.0), fallback)


class Trainer:
    def __init__(
        self,
        model: PFCBM,
        train_cache: SplitCache,
        val_cache: Optional[SplitCache],
        cfg: TrainerConfig,
        output_dir: str,
        device: torch.device,
        use_wandb: bool = False,
        run_name: Optional[str] = None,
        annotated_indices: Optional[torch.Tensor] = None,
    ) -> None:
        if cfg.mode not in ("joint", "sequential"):
            raise ValueError(f"unknown trainer mode {cfg.mode!r}")
        self.model = model.to(device)
        self.device = device
        self.cfg = cfg
        self.train_cache = train_cache
        self.val_cache = val_cache
        self.output_dir = output_dir
        # Training-image indices whose keypoints supervise the alignment loss.
        # None means every image.
        self.annotated_indices = annotated_indices
        os.makedirs(output_dir, exist_ok=True)
        self.train_fg_targets = self._init_fg_targets()
        self.train_alignment_targets = self._init_alignment_targets()
        self.logger = RunLogger(
            output_dir=output_dir,
            use_wandb=use_wandb,
            config={"trainer": asdict(cfg)},
            run_name=run_name,
        )

    @staticmethod
    def _format_train_avg(stats: Dict[str, float]) -> str:
        keys = ("loss", "cls", "concept", "fg", "alignment", "entropy")
        return " ".join(f"{k}={stats[k]:.4f}" for k in keys if k in stats)

    def _init_fg_targets(self) -> torch.Tensor:
        uses_fg_loss = self.cfg.stage1.fg > 0 or self.cfg.stage2.fg > 0
        if self.cfg.fg_target == "bbox" or not uses_fg_loss:
            return self.train_cache.bbox_masks
        if self.cfg.fg_target == "pca_prior":
            num_patches = int(self.train_cache.meta.num_patches)
            patch_grid = int(round(num_patches ** 0.5))
            if patch_grid * patch_grid != num_patches:
                raise ValueError(
                    f"num_patches must be a square grid for PCA prior, got {num_patches}"
                )
            print("fitting PCA foreground prior on train split", flush=True)
            estimator = PcaForegroundPrior(patch_grid, self.cfg.pca_prior)
            estimator.fit(self.train_cache.features)
            return estimator.transform(self.train_cache.features)
        raise ValueError(f"unknown fg_target {self.cfg.fg_target!r}")

    def _init_alignment_targets(self) -> torch.Tensor:
        uses_alignment_loss = self.cfg.stage1.alignment > 0 or self.cfg.stage2.alignment > 0
        if self.cfg.alignment_target == "merged_gt" or not uses_alignment_loss:
            targets = merge_symmetric_keypoints(self.train_cache.keypoints)
        elif self.cfg.alignment_target == "pseudo_keypoints":
            if self.train_cache.pseudo_keypoints is None:
                raise FileNotFoundError(
                    "train pseudo-keypoints missing in cache; run "
                    "scripts/build_pseudo_keypoints.py first"
                )
            targets = self.train_cache.pseudo_keypoints
        else:
            raise ValueError(f"unknown alignment_target {self.cfg.alignment_target!r}")

        if self.annotated_indices is not None:
            n = targets.shape[0]
            keep = torch.zeros(n, dtype=torch.bool)
            keep[self.annotated_indices] = True
            targets = targets.clone()
            # Column 2 is the visibility flag the alignment loss masks on;
            # zeroing it drops non-annotated images from the loss entirely
            # while leaving their features and concept labels intact.
            targets[~keep, :, 2] = 0.0
            print(
                f"alignment supervision restricted to {int(keep.sum())}/{n} "
                f"training images ({100.0 * keep.float().mean():.2f}%)",
                flush=True,
            )
        return targets

    def _epoch(
        self,
        loader: DataLoader,
        loss_fn: CombinedLoss,
        optimizer: torch.optim.Optimizer,
        stage: int,
        epoch: int,
        epoch_display: str,
    ) -> Dict[str, float]:
        self.model.train()
        sums: Dict[str, float] = defaultdict(float)
        recent: Dict[str, float] = defaultdict(float)
        n_batches = recent_n = 0
        log_every = max(1, int(self.cfg.log_every))
        n_steps = len(loader)

        pbar = tqdm(loader, desc=epoch_display, total=n_steps, unit="batch",
                    dynamic_ncols=True, leave=True)
        for batch_idx, batch in enumerate(pbar):
            total, report = _run_batch(self.model, loss_fn, batch, self.device)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.grad_clip)
            optimizer.step()
            for k, v in report.items():
                sums[k] += v
                recent[k] += v
            n_batches += 1
            recent_n += 1
            step = batch_idx + 1
            if step % log_every == 0 or step == n_steps:
                avg_recent = {k: recent[k] / recent_n for k in recent}
                pbar.set_postfix_str(self._format_train_avg(avg_recent), refresh=False)
                recent.clear()
                recent_n = 0
        pbar.close()

        avg = {k: v / max(1, n_batches) for k, v in sums.items()}
        avg["stage"] = stage
        avg["epoch"] = epoch
        return avg

    def _validate(self, train_stats: Dict[str, float], stage_label: str) -> Optional[Dict[str, float]]:
        epoch = int(train_stats["epoch"])
        self.logger.log({"train/" + k: v for k, v in train_stats.items()}, step=epoch)
        print(f"[{stage_label}] epoch {epoch + 1}  "
              f"train (avg): {self._format_train_avg(train_stats)}", flush=True)
        if self.val_cache is None:
            return None
        val_stats = evaluate_quick(self.model, self.val_cache, self.device)
        self.logger.log({"val/" + k: v for k, v in val_stats.items()}, step=epoch)
        print(f"  val: top1={val_stats['top1']:.3f}  top5={val_stats['top5']:.3f}  "
              f"mean_concept_auc={val_stats['mean_concept_auc']:.3f}", flush=True)
        return val_stats

    def fit(self) -> None:
        loader = _make_loader(
            self.train_cache,
            self.train_fg_targets,
            self.train_alignment_targets,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            shuffle=True,
        )

        # -------- Stage 1: concept path only --------
        optimizer, loss_fn = build_stage1(self.model, self.cfg.stage1)
        s1_epochs = self.cfg.stage1.epochs
        for epoch in range(s1_epochs):
            stats = self._epoch(loader, loss_fn, optimizer, stage=1, epoch=epoch,
                                epoch_display=f"S1 {epoch + 1}/{s1_epochs}")
            self._validate(stats, "stage1")
        self._save("stage1.pt")

        # -------- Stage 2: joint or sequential --------
        if self.cfg.mode == "joint":
            optimizer, scheduler, loss_fn = build_stage2(self.model, self.cfg.stage2)
            s2_epochs, label = self.cfg.stage2.epochs, "stage2"
        else:
            optimizer, scheduler, loss_fn = build_stage2_sequential(self.model, self.cfg.stage2_seq)
            s2_epochs, label = self.cfg.stage2_seq.epochs, "stage2-seq"
            print("concept modules frozen; training classifier only (sequential CBM)", flush=True)

        best = {"score": -1.0, "epoch": -1}
        for i in range(s2_epochs):
            epoch = s1_epochs + i
            stats = self._epoch(loader, loss_fn, optimizer, stage=2, epoch=epoch,
                                epoch_display=f"S2 {i + 1}/{s2_epochs} (global ep {epoch + 1})")
            scheduler.step()
            val_stats = self._validate(stats, label)
            if val_stats is not None and val_stats["top1"] > best["score"]:
                best = {"score": val_stats["top1"], "epoch": epoch}
                self._save("best.pt")
                print(f"  new best val top1={best['score']:.3f} "
                      f"(epoch {epoch + 1}) -> best.pt", flush=True)
            if (i + 1) % self.cfg.checkpoint_every == 0:
                self._save(f"stage2_epoch{epoch}.pt")

        self._save("final.pt")
        if self.val_cache is not None:
            print(f"training finished. best val top1={best['score']:.3f} "
                  f"(epoch {best['epoch'] + 1})", flush=True)
        self.logger.close()

    def _save(self, name: str) -> None:
        torch.save({"state_dict": self.model.state_dict()}, os.path.join(self.output_dir, name))
