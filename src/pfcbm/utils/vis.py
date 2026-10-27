"""Attention / concept visualization helpers.

All functions avoid importing matplotlib at module load time so unit tests
stay lightweight.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch


def attention_to_heatmap(
    attn: torch.Tensor, patch_grid: int
) -> np.ndarray:
    """Reshape a ``[N]`` attention vector to ``[patch_grid, patch_grid]``."""
    if attn.ndim != 1 or attn.shape[0] != patch_grid * patch_grid:
        raise ValueError(f"attn {attn.shape} must be [{patch_grid**2}]")
    return attn.detach().cpu().numpy().reshape(patch_grid, patch_grid)


def _attention_rgba(
    heat_2d: np.ndarray,
    cmap: str = "hot",
    gamma: float = 0.6,
    max_alpha: float = 0.72,
) -> np.ndarray:
    """Convert a [H, W] heatmap to an RGBA array.

    Alpha scales with the attention value after normalization so near-zero
    regions are transparent and the original image shows through.  The default
    "hot" colormap (black -> red -> orange -> yellow -> white) avoids the blue
    cast that rainbow-style colormaps produce on softmax-normalized maps: at
    low attention the region is simply transparent, and high-attention peaks
    glow warm orange/yellow on top of the natural image.
    """
    import matplotlib.pyplot as plt
    heat = heat_2d.astype(np.float32)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    heat = heat ** gamma
    rgba = plt.get_cmap(cmap)(heat).astype(np.float32)   # [H, W, 4]
    rgba[:, :, 3] = heat * max_alpha
    return rgba


def overlay_attention(
    image,
    heatmap: np.ndarray,
    title: str = "",
    keypoint_xy: Optional[tuple[float, float]] = None,
    save_path: Optional[str] = None,
) -> None:
    """Save a side-by-side overlay of image + heatmap (optionally + keypoint)."""
    import cv2
    import matplotlib.pyplot as plt

    H, W = image.height, image.width
    heat_full = cv2.resize(heatmap, (W, H), interpolation=cv2.INTER_LINEAR)
    rgba = _attention_rgba(heat_full)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(image, alpha=0.75)
    axes[1].imshow(rgba)
    if keypoint_xy is not None:
        axes[1].plot(keypoint_xy[0], keypoint_xy[1], "r+",
                     markersize=15, markeredgewidth=3)
    axes[1].set_title(title)
    axes[1].axis("off")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parts_grid(
    image,
    attn: torch.Tensor,            # [P, N]
    part_names: Sequence[str],
    patch_grid: int,
    save_path: Optional[str] = None,
) -> None:
    """4-column grid of per-part attention overlays.

    Uses an alpha-scaled RGBA overlay so low-attention regions are transparent
    and the bird remains visible beneath the colormap.
    """
    import cv2
    import matplotlib.pyplot as plt

    P, N = attn.shape
    if N != patch_grid * patch_grid:
        raise ValueError(N)

    cols = 4
    rows = (P + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_2d(axes)

    W, H = image.width, image.height
    for p in range(P):
        r, c = divmod(p, cols)
        heat = attn[p].detach().cpu().numpy().reshape(patch_grid, patch_grid)
        heat_full = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
        rgba = _attention_rgba(heat_full)
        axes[r, c].imshow(image, alpha=0.75)
        axes[r, c].imshow(rgba)
        axes[r, c].set_title(part_names[p], fontsize=10, fontweight="bold")
        axes[r, c].axis("off")
    for p in range(P, rows * cols):
        r, c = divmod(p, cols)
        axes[r, c].axis("off")

    fig.tight_layout(pad=0.4)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def patch_rc_to_pixel_xy(
    row: float,
    col: float,
    *,
    resolution: int,
    patch_grid: int,
) -> tuple[float, float]:
    """Patch (row, col) center -> pixel ``(x, y)`` on a square ``resolution`` canvas."""
    psz = resolution / patch_grid
    x = (float(col) + 0.5) * psz
    y = (float(row) + 0.5) * psz
    return x, y


def save_concept_grounding_panel(
    image,
    entries: list[dict],
    patch_grid: int,
    save_path: str,
    *,
    resolution: int | None = None,
    ncols: int = 3,
) -> None:
    """Grid of concept titles + part attention overlays (spatial grounding).

    Each ``entries`` dict may contain:

    * ``title`` (str): caption above the panel.
    * ``attn`` (``torch.Tensor``): length ``patch_grid ** 2`` attention weights.
    * ``markers`` (optional): list of ``(x, y, color)`` pixel coords on the
      same image (e.g. merged keypoint, predicted centroid).
    """
    import matplotlib.pyplot as plt

    if not entries:
        return
    if resolution is not None and (image.width != resolution or image.height != resolution):
        raise ValueError(
            f"image size ({image.width}, {image.height}) != resolution {resolution}"
        )
    n = len(entries)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    N = patch_grid * patch_grid
    for ax in axes[n:]:
        ax.axis("off")

    W, H = image.width, image.height
    import cv2

    for ax, ent in zip(axes[:n], entries):
        title = ent["title"]
        attn = ent["attn"]
        if attn.shape[0] != N:
            raise ValueError(f"attn length {attn.shape[0]} != {N}")
        heat = attn.detach().float().cpu().numpy().reshape(patch_grid, patch_grid)
        heat_full = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
        rgba = _attention_rgba(heat_full)
        ax.imshow(image, alpha=0.75)
        ax.imshow(rgba)
        for m in ent.get("markers", []) or []:
            x, y, color = m[0], m[1], m[2] if len(m) > 2 else "w"
            ax.plot(x, y, "+", color=color, ms=14, mew=2.5)
        ax.set_title(title, fontsize=8, linespacing=1.35)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_combined_grounding_figure(
    image,
    attn: torch.Tensor,            # [P, N]
    part_names: Sequence[str],
    concept_entries: list[dict],
    patch_grid: int,
    save_path: str,
    *,
    gt_label: str = "",
    pred_label: str = "",
) -> None:
    """Single figure with the parts grid on top and the concept panel below.

    This is the layout used in the paper appendix: the 12 part attention maps
    sit in a 3×4 grid (top half) and the top-k concept panels fill the bottom
    half, so a reader can trace which part attention each concept reads from.
    """
    import cv2
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    P, N = attn.shape
    n_concepts = len(concept_entries)
    if n_concepts == 0:
        return

    # Parts: 3 rows × 4 cols.  Concepts: ceil(n/3) rows × 3 cols.
    part_rows, part_cols = (P + 3) // 4, 4
    con_cols = 3
    con_rows = (n_concepts + con_cols - 1) // con_cols

    W, H = image.width, image.height

    fig = plt.figure(figsize=(4 * part_cols, 3.8 * part_rows + 3.4 * con_rows))
    correct = (gt_label == pred_label) if gt_label and pred_label else None
    color = "green" if correct else ("red" if correct is not None else "black")
    title_str = f"GT: {gt_label}   Pred: {pred_label}"
    fig.suptitle(title_str, fontsize=11, color=color, fontweight="bold", y=0.995)

    gs = gridspec.GridSpec(
        part_rows + con_rows, max(part_cols, con_cols),
        figure=fig, hspace=0.35, wspace=0.08,
    )

    # --- Part attention grid (top) ---
    for p in range(P):
        r, c = divmod(p, part_cols)
        ax = fig.add_subplot(gs[r, c])
        heat = attn[p].detach().cpu().numpy().reshape(patch_grid, patch_grid)
        heat_full = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
        rgba = _attention_rgba(heat_full)
        ax.imshow(image, alpha=0.75)
        ax.imshow(rgba)
        ax.set_title(part_names[p], fontsize=9, fontweight="bold")
        ax.axis("off")
    for p in range(P, part_rows * part_cols):
        r, c = divmod(p, part_cols)
        ax = fig.add_subplot(gs[r, c])
        ax.axis("off")

    # --- Concept panels (bottom) ---
    Nc = patch_grid * patch_grid
    for idx, ent in enumerate(concept_entries):
        r, c = divmod(idx, con_cols)
        ax = fig.add_subplot(gs[part_rows + r, c])
        heat = ent["attn"].detach().float().cpu().numpy().reshape(patch_grid, patch_grid)
        heat_full = cv2.resize(heat, (W, H), interpolation=cv2.INTER_LINEAR)
        rgba = _attention_rgba(heat_full)
        ax.imshow(image, alpha=0.75)
        ax.imshow(rgba)
        for m in ent.get("markers", []) or []:
            x, y, col_ = m[0], m[1], m[2] if len(m) > 2 else "w"
            ax.plot(x, y, "+", color=col_, ms=13, mew=2.5)
        ax.set_title(ent["title"], fontsize=7.5, linespacing=1.3)
        ax.axis("off")
    for idx in range(n_concepts, con_rows * con_cols):
        r, c = divmod(idx, con_cols)
        ax = fig.add_subplot(gs[part_rows + r, c])
        ax.axis("off")

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
