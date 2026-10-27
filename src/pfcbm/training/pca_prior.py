"""Unsupervised PCA-based soft foreground prior for patch tokens.

The prior is fit once on train-split frozen DINO features, then reused as a
soft target for the learnable foreground gate. The goal is not to replace the
gate with PCA directly, but to bootstrap it with a weak objectness signal when
bird bounding boxes are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PcaPriorConfig:
    max_fit_patches: int = 100_000
    fit_q: int = 5
    random_seed: int = 0
    center_fraction: float = 0.5
    object_quantile: float = 0.75
    temperature: float = 0.5
    smooth_kernel: int = 3
    batch_size: int = 128
    eps: float = 1e-6


class PcaForegroundPrior:
    """Fits several PCA directions and picks the best one per image."""

    def __init__(self, patch_grid: int, cfg: PcaPriorConfig) -> None:
        if patch_grid <= 0:
            raise ValueError(f"patch_grid must be positive, got {patch_grid}")
        if not 0.0 < cfg.center_fraction <= 1.0:
            raise ValueError(
                f"center_fraction must be in (0, 1], got {cfg.center_fraction}"
            )
        if not 0.0 < cfg.object_quantile < 1.0:
            raise ValueError(
                f"object_quantile must be in (0, 1), got {cfg.object_quantile}"
            )
        if cfg.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {cfg.temperature}")
        if cfg.max_fit_patches <= 0:
            raise ValueError(
                f"max_fit_patches must be positive, got {cfg.max_fit_patches}"
            )
        if cfg.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {cfg.batch_size}")
        self.patch_grid = patch_grid
        self.cfg = cfg
        self.mean: torch.Tensor | None = None
        self.components: torch.Tensor | None = None

    def fit(self, train_features: torch.Tensor) -> "PcaForegroundPrior":
        """Fit a small bank of global PCA directions from sampled train patches."""
        sample = self._sample_patches(train_features)
        sample = F.normalize(sample.float(), dim=-1, eps=self.cfg.eps)
        mean = sample.mean(dim=0)
        centered = sample - mean
        q = max(1, min(self.cfg.fit_q, centered.shape[0], centered.shape[1]))
        _, _, v = torch.pca_lowrank(centered, q=q, center=False)
        components = F.normalize(v[:, :q].T.contiguous(), dim=1, eps=self.cfg.eps)
        self.mean = mean.cpu()
        self.components = components.cpu()
        return self

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        """Convert patch features into a soft foreground prior in [0, 1]."""
        if self.mean is None or self.components is None:
            raise RuntimeError("PcaForegroundPrior must be fit before transform().")
        N, num_patches, _ = features.shape
        priors = torch.empty((N, num_patches), dtype=torch.float32)
        mean = self.mean
        components = self.components
        for start in range(0, N, self.cfg.batch_size):
            end = min(start + self.cfg.batch_size, N)
            batch = F.normalize(features[start:end].float(), dim=-1, eps=self.cfg.eps)
            scores = torch.einsum("bnd,kd->bkn", batch - mean, components)
            scores = self._select_best_scores(scores)
            threshold = torch.quantile(
                scores, self.cfg.object_quantile, dim=1, keepdim=True
            )
            scale = scores.std(dim=1, keepdim=True, unbiased=False).clamp_min(
                self.cfg.eps
            )
            logits = (scores - threshold) / (self.cfg.temperature * scale)
            prior = torch.sigmoid(logits)
            if self.cfg.smooth_kernel > 1:
                prior = self._smooth(prior)
            priors[start:end] = prior.clamp_(0.0, 1.0).cpu()
        return priors

    def _sample_patches(self, train_features: torch.Tensor) -> torch.Tensor:
        N, num_patches, _ = train_features.shape
        num_samples = min(self.cfg.max_fit_patches, N * num_patches)
        g = torch.Generator(device="cpu")
        g.manual_seed(self.cfg.random_seed)
        image_idx = torch.randint(N, (num_samples,), generator=g)
        patch_idx = torch.randint(num_patches, (num_samples,), generator=g)
        return train_features[image_idx, patch_idx]

    def _select_best_scores(self, scores: torch.Tensor) -> torch.Tensor:
        """Orient each candidate PC and pick the most object-like one per image."""
        center_mask = self._center_mask()
        border_mask = ~center_mask
        if not torch.any(border_mask):
            return scores[:, 0]
        center_mean = scores[:, :, center_mask].mean(dim=-1)
        border_mean = scores[:, :, border_mask].mean(dim=-1)
        flip_mask = (center_mean < border_mean).unsqueeze(-1)
        oriented = torch.where(flip_mask, -scores, scores)
        oriented_center = oriented[:, :, center_mask].mean(dim=-1)
        oriented_border = oriented[:, :, border_mask].mean(dim=-1)
        objectness = oriented_center - oriented_border
        best_idx = objectness.argmax(dim=1)
        batch_idx = torch.arange(scores.shape[0], device=scores.device)
        return oriented[batch_idx, best_idx]

    def _center_mask(self) -> torch.Tensor:
        frac = self.cfg.center_fraction
        span = max(1, int(round(self.patch_grid * frac)))
        start = max(0, (self.patch_grid - span) // 2)
        end = min(self.patch_grid, start + span)
        mask = torch.zeros((self.patch_grid, self.patch_grid), dtype=torch.bool)
        mask[start:end, start:end] = True
        return mask.reshape(-1)

    def _smooth(self, prior: torch.Tensor) -> torch.Tensor:
        kernel = int(self.cfg.smooth_kernel)
        if kernel % 2 == 0:
            raise ValueError(f"smooth_kernel must be odd, got {kernel}")
        batch = prior.view(prior.shape[0], 1, self.patch_grid, self.patch_grid)
        smoothed = F.avg_pool2d(batch, kernel_size=kernel, stride=1, padding=kernel // 2)
        return smoothed.reshape(prior.shape[0], self.patch_grid * self.patch_grid)
