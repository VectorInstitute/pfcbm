# PF-CBM

PF-CBM is a concept bottleneck model that routes each concept to a named object part. A frozen DINOv3 backbone supplies patch features. A soft foreground gate, part queries with a learnable Gaussian spatial prior, and a global token produce concept probabilities, and a linear classifier reads those probabilities. This repository contains the code, configs, and experiment manifests needed to reproduce the CUB-200-2011 results in the paper.

## Install

The environment is pinned in `uv.lock` (Python 3.11, PyTorch 2.6.0 with CUDA 12.6).

```bash
uv sync
uv run pytest
```

The PyTorch cu126 index publishes `torch` without its CUDA library dependencies, so `pyproject.toml` pins the exact `nvidia-*` wheels that `torch 2.6.0+cu126` expects. No environment script or symlink is needed.

## Data and feature cache

Download CUB-200-2011 and note the path to the `CUB_200_2011` directory (it holds `images.txt`, `attributes/`, `parts/`, and so on). DINOv3 weights are gated on Hugging Face, so accept the license on the model page and run `huggingface-cli login` once.

Training never runs the backbone. It reads a cache of patch features built once per cropping setting. The paper uses two caches, one cropped to the padded bird box and one on the full image.

```bash
uv run python scripts/extract_features.py --config box_kp     dataset.root=/path/to/CUB_200_2011
uv run python scripts/extract_features.py --config boxfree_kp dataset.root=/path/to/CUB_200_2011
```

This writes `cache/cub200_facebook-dinov3-vitb16-pretrain-lvd1689m_512_{bbox,full}/`, about 18 GB each. The backbone is pinned to Hugging Face revision `5931719e67bbdb9737e363e781fb0c67687896bc`. If you received a copy of the paper's cache instead, place it under `cache/` and check it with `cd cache && sha256sum -c SHA256SUMS`. Every script accepts `cache.root=...` to read a cache stored elsewhere.

The validation split is a class-stratified 10% of the official training split (seed 0), giving 5394 train, 600 val, and 5794 test images.

## Reproducing the paper

Each paper table has a manifest in `experiments/manifests/`. A manifest row names a config, the seeds, and any overrides. The runner trains each run, evaluates it on the test split, and skips steps that have already finished, so it can be restarted after an interruption.

```bash
uv run python experiments/run.py experiments/manifests/main.tsv        # Table 1, 16 runs
uv run python experiments/run.py experiments/manifests/budget.tsv      # Table 2 and Figure 2a, 18 runs
uv run python experiments/run.py experiments/manifests/sequential.tsv  # Table 3, 3 runs

uv run python analysis/consolidate.py                                  # results/tables.md, results/summary.json
uv run python analysis/plot_budget.py                                  # Figure 2a
```

A run takes roughly 8 minutes on a single A40 or RTX 4080, plus a few minutes of evaluation. Runs land in `outputs/<manifest>/<id>/seed<seed>/`, each with `config.yaml` (the resolved config), `provenance.json` (git commit, library versions, GPU, cache metadata), checkpoints, `metrics.jsonl`, and `eval_test.json`.

On a Slurm cluster, submit each manifest as an array with one task per run. Cluster settings are passed to `sbatch` rather than stored in the repository.

```bash
N=$(uv run python experiments/run.py experiments/manifests/budget.tsv --list | wc -l)
sbatch --array=0-$((N-1)) --partition=<partition> --gres=gpu:1 --time=00:45:00 \
    experiments/slurm_array.sbatch experiments/manifests/budget.tsv
```

The qualitative figures need the raw images:

```bash
uv run python scripts/visualize_grounding.py --run-dir outputs/main/boxfree_prior_kp/seed0 \
    --num-samples 12 dataset.root=/path/to/CUB_200_2011
uv run python analysis/visualize_budget_grid.py --index 380 dataset.root=/path/to/CUB_200_2011
```

## Running a single experiment

```bash
uv run python scripts/train.py --config-name boxfree_prior_kp seed=1 trainer.alignment_fraction=0.05
uv run python scripts/evaluate.py --run-dir outputs/boxfree_prior_kp/seed1
uv run python scripts/calibrate.py --run-dir outputs/boxfree_prior_kp/seed1
```

Any config key can be overridden as `key=value`. Paths are never absolute in the configs. `cache.root` and `output_dir` are relative to the working directory, and `dataset.root` is a required argument for the scripts that read raw images.

## Configurations

The configs live in `src/pfcbm/configs/`. Each name lists the supervision it uses. `box` means the foreground gate is trained against the bird bounding box, `boxfree` means it is trained against an unsupervised PCA foreground target on full images, `prior` adds the learnable Gaussian spatial prior, and `kp` means the centroid alignment loss is on, using per-image keypoints.

| Config | Paper | Previous name (selfground-cbm) |
|---|---|---|
| `box_kp` | Table 1, baseline | `cub200_pfcbm` |
| `box_prior_kp` | Table 1, spatial prior, box, kp align | `cub200_pfcbm_global_tokens_spatial_prior` |
| `box_prior` | Table 1, spatial prior, box, no kp align | `cub200_pfcbm_spatial_prior_noalign` |
| `boxfree_kp` | Table 1, box-free + PCA | `cub200_pfcbm_no_bbox_pca_prior` |
| `boxfree_tight_kp` | Table 1, box-free + tight PCA | `cub200_pfcbm_no_bbox_pca_prior_tight_gate` |
| `boxfree_prior_kp` | Table 1, ours; Tables 2 and 3 | `cub200_pfcbm_global_tokens_no_bbox_spatial_prior` |
| `boxfree_prior` | Table 1, no kp align; budget 0 | `cub200_pfcbm_global_tokens_no_bbox_spatial_prior_noalign` |
| `boxfree` | Table 1, no prior, no kp | `cub200_pfcbm_no_bbox_no_kp_pca_prior` |
| `boxfree_pseudokp` | Table 1, pseudo-kp | `cub200_pfcbm_no_bbox_pca_pseudo_kp` |
| `boxfree_tight_pseudokp` | Table 1, pseudo-kp tight | `cub200_pfcbm_no_bbox_pca_pseudo_kp_tight_gate` |
| `boxfree_prior_kp_cbm112` | Table 3, Joint-112 | `cub200_pfcbm_global_tokens_no_bbox_spatial_prior_cbm112` |
| `boxfree_prior_kp_seq` | Table 3, Sequential-312 | `..._no_bbox_spatial_prior_sequential` |
| `boxfree_prior_kp_seq_cbm112` | Table 3, Sequential-112 | `..._no_bbox_spatial_prior_sequential_cbm112` |

Every model has one global token. The `global_tokens` part of the old names dates from a refactor that made it the default, so it does not distinguish configs.

## Layout

```
src/pfcbm/          package: data, models, losses, training, evaluation, configs
  experiment.py     config loading, cache and model construction shared by all scripts
scripts/            extract_features, train, evaluate, calibrate, build_pseudo_keypoints,
                    visualize_grounding, build_concept_part_map
experiments/        run.py, manifests/, slurm_array.sbatch
analysis/           consolidate, plot_budget, visualize_budget_grid
tests/
```

## Provenance

This repository was created from `selfground-cbm` at commit `d5f4151` (tag `pre-migration`), keeping only the code the paper depends on.
