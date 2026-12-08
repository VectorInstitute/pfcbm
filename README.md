# PF-CBM - Part Factorized Concept Bottelneck Model

PF-CBM is a concept bottleneck model that ties every concept to a named object part. A frozen DINOv3 backbone supplies patch features. A soft foreground gate decides which patches belong to the object, one attention query per part (optionally biased by a learnable Gaussian spatial prior) pools the patches for that part, and one global query pools the whole object. Each concept is predicted only from the token of the part it is assigned to, or from the global token, and a linear classifier reads the resulting concept probabilities.

This method was presented in our paper entitled [Spatially Grounded Concept Bottleneck Models via Part-Factorized Attention](https://arxiv.org/html/2606.04364v3) and can be adapted to other datasets. The sections below walk through setup, a first training run, editing configs, reproducing the paper, and building the concept-to-part mapping for a new dataset.

## 1. Requirements

- Linux with an NVIDIA GPU. Training reads cached features which is computed once for the dataset, so 16 GB of GPU memory is plenty.
- [uv](https://docs.astral.sh/uv/) for the Python environment.
- About 40 GB of disk: 1.2 GB for CUB, 0.3 GB for the DINOv3 weights, and about 18 GB for each of the two feature caches.
- A Hugging Face account, because the DINOv3 weights are gated.

## 2. Install

```bash
git clone <this repository> pfcbm && cd pfcbm
uv sync
uv run pytest
```

`uv sync` creates `.venv` from `uv.lock` (Python 3.11, PyTorch 2.6.0 with CUDA 12.6) and installs the package in editable mode. The tests take a few seconds and need no data or GPU.

The PyTorch cu126 index publishes `torch` without its CUDA library dependencies, so `pyproject.toml` pins the exact `nvidia-*` wheels that `torch 2.6.0+cu126` expects. No environment script or symlink is needed. A quick check:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. Download CUB-200-2011

CUB-200-2011 is distributed by Caltech at <https://data.caltech.edu/records/65de6-vqs59>.

```bash
mkdir -p ~/data && cd ~/data
wget -O CUB_200_2011.tgz "https://data.caltech.edu/records/65de6-vqs59/files/CUB_200_2011.tgz?download=1"
tar -xzf CUB_200_2011.tgz
```

The loader expects the standard layout below. `attributes.txt` (the 312 attribute names) ships next to the `CUB_200_2011` folder rather than inside it, and the loader looks in both places.

```
~/data/
  attributes.txt
  CUB_200_2011/
    images.txt  classes.txt  image_class_labels.txt  train_test_split.txt  bounding_boxes.txt
    attributes/image_attribute_labels.txt
    parts/part_locs.txt
    images/001.Black_footed_Albatross/...
```

From here on, `dataset.root` means the path to the `CUB_200_2011` folder, for example `$HOME/data/CUB_200_2011`. Write it with `$HOME` or as an absolute path, because the shell does not expand `~` inside `key=value` arguments. The validation set is a class-stratified 10% of the official training split (seed 0), which gives 5394 train, 600 val, and 5794 test images.

## 4. Download DINOv3

The backbone is `facebook/dinov3-vitb16-pretrain-lvd1689m`, pinned to revision `5931719e67bbdb9737e363e781fb0c67687896bc` in `src/pfcbm/configs/base.yaml`.

1. Open <https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m> while signed in and accept the license. Access is usually granted within minutes.
2. Create a read token at <https://huggingface.co/settings/tokens> and log in once:

   ```bash
   uv run hf auth login
   ```

3. Optionally download the weights ahead of time, for example on a login node before a cluster job without internet access:

   ```bash
   uv run hf download facebook/dinov3-vitb16-pretrain-lvd1689m \
       --revision 5931719e67bbdb9737e363e781fb0c67687896bc
   ```

The weights land in the Hugging Face cache (`~/.cache/huggingface/hub` unless `HF_HOME` is set). `extract_features.py` also accepts `--hf-cache-dir` to read them from elsewhere, and setting `HF_HUB_OFFLINE=1` stops it from contacting the Hub once the files are local. Only feature extraction loads the backbone; training and evaluation never do.

## 5. Build the feature cache

Features are extracted once per cropping setting. The paper uses two caches, one cropped to the padded bird box (`box_*` configs) and one on the full image (`boxfree*` configs).

```bash
uv run python scripts/extract_features.py --config box_kp     dataset.root=$HOME/data/CUB_200_2011
uv run python scripts/extract_features.py --config boxfree_kp dataset.root=$HOME/data/CUB_200_2011
```

Each takes about 5 minutes on a modern NVIDIA GPU. The backbone, revision, resolution, and cropping are read from the config's `cache` block, so the cache is written exactly where training will look for it:

```
cache/cub200_facebook-dinov3-vitb16-pretrain-lvd1689m_512_bbox/
cache/cub200_facebook-dinov3-vitb16-pretrain-lvd1689m_512_full/
```

Each folder holds, per split, the fp16 patch features as a raw memmap (`{split}_patch_features.npy`, shape `[N, 1024, 768]` at 512 px), the box patch mask, concept labels and certainties, class labels, image ids, and keypoints in patch units, plus a `meta.json`. Other useful flags are `--batch-size` (default 16), `--splits`, and `--pad` (box padding, default 0.1).

If you were given a copy of the paper's cache, put it under `cache/` and verify it:

```bash
cd cache && sha256sum -c SHA256SUMS
```

To keep the cache somewhere else, pass `cache.root=/path/to/cache` to every command, or set it once in a config (section 8).

## 6. Train and evaluate a model

```bash
uv run python scripts/train.py --config-name boxfree_prior_kp seed=0
```

This trains the paper's headline model, the box-free foreground target plus the Gaussian spatial prior with keypoint alignment. Stage 1 trains the concept path for 10 epochs and Stage 2 trains everything jointly for 90 more, which takes about 8 minutes on a modern NVIDIA GPU. Everything goes to `output_dir`, which defaults to `outputs/<config name>/seed<seed>`:

| File | Contents |
|---|---|
| `config.yaml` | the fully resolved config of the run |
| `provenance.json` | git commit and dirty flag, library versions, GPU, cache metadata |
| `metrics.jsonl` | per-epoch training losses and validation top-1, top-5, concept AUC |
| `stage1.pt`, `best.pt`, `final.pt` | checkpoints; `best.pt` has the best validation top-1 in Stage 2 |
| `stage2_epoch*.pt` | periodic checkpoints (`trainer.checkpoint_every`) |

Evaluate on the test split:

```bash
uv run python scripts/evaluate.py --run-dir outputs/boxfree_prior_kp/seed0
```

This writes `eval_test.json` (top-1/top-5, mean concept AUC, ECE, F1, concept-class mutual information, pointing accuracy, centroid distance, and test-time intervention results), `eval_test_arrays.npz` (per-concept arrays and raw predictions), and `eval_test_intervention_curves.npz`. Use `--split val` to evaluate on validation.

Optional follow-ups:

```bash
# Per-concept decision thresholds fitted on val, reported on test
uv run python scripts/calibrate.py --run-dir outputs/boxfree_prior_kp/seed0

# Gate, part attention, and per-concept grounding figures (needs raw images)
uv run python scripts/visualize_grounding.py --run-dir outputs/boxfree_prior_kp/seed0 \
    --num-samples 12 dataset.root=$HOME/data/CUB_200_2011
```

`visualize_grounding.py` also takes `--indices` to render specific images and `--calibration` to use the thresholds from `calibrate.py`.

## 7. Choosing a configuration

The configs live in `src/pfcbm/configs/`. Each name lists the supervision it uses:

- `box` trains the foreground gate against the bird bounding box (box-cropped cache).
- `boxfree` trains it against an unsupervised PCA foreground target on full images.
- `tight` uses a stricter PCA target.
- `prior` adds the learnable Gaussian spatial prior on part attention.
- `kp` turns on the centroid alignment loss against per-image keypoints.
- `pseudokp` aligns to pseudo-keypoints built from k-means part prototypes instead.
- `seq` trains Stage 2 sequentially (concepts frozen, classifier only).
- `cbm112` uses the 112-attribute subset of Koh et al. (2020).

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

The pseudo-keypoint configs need their keypoints built once before training. The experiment runner does this automatically; by hand it is

```bash
uv run python scripts/build_pseudo_keypoints.py --config boxfree_pseudokp
```

which writes `{split}_pseudo_keypoints_pca.pt` into the full-image cache. Each variant has its own tag (`trainer.pseudo_keypoints.tag`), so variants never overwrite each other.

## 8. Editing configs

Configs are [Hydra](https://hydra.cc) YAML files. `base.yaml` holds every setting with its default, and each experiment config inherits from `base.yaml` (or from another experiment config) and overrides only what differs:

```yaml
# src/pfcbm/configs/boxfree_prior_kp.yaml
defaults:
  - boxfree_kp     # inherit everything from boxfree_kp ...
  - _self_         # ... then apply the keys below on top
name: boxfree_prior_kp
model:
  spatial_prior: true
```

There are three ways to change a setting, from most to least temporary.

On the command line, any key can be overridden as `key=value`. This is the right tool for sweeps and one-off runs:

```bash
uv run python scripts/train.py --config-name boxfree_prior_kp seed=2 \
    trainer.alignment_fraction=0.05 trainer.stage2.epochs=60 \
    cache.root=/scratch/pfcbm_cache output_dir=outputs/try_af005
```

To add a new experiment, create a YAML file in `src/pfcbm/configs/`, set `name`, and inherit from the closest existing config. Because the package is installed in editable mode, the new file is visible to every script immediately:

```yaml
# src/pfcbm/configs/boxfree_prior_kp_strong_align.yaml
defaults:
  - boxfree_prior_kp
  - _self_
name: boxfree_prior_kp_strong_align
trainer:
  stage1:
    alignment: 1.0
  stage2:
    alignment: 1.0
```

```bash
uv run python scripts/train.py --config-name boxfree_prior_kp_strong_align
```

Edit `base.yaml` only to change a default for every experiment, for example a shared `cache.root` on your machine. Note that this also changes what every paper config means.

Hydra rejects keys that do not exist in the config, which catches typos. To add a genuinely new key from the command line, prefix it with `+`.

The keys you are most likely to touch:

| Key | Default | Meaning |
|---|---|---|
| `seed` | 0 | seeds Python, NumPy, and PyTorch; also picks the annotated subset when `alignment_fraction < 1` |
| `output_dir` | `outputs/${name}/seed${seed}` | where checkpoints and logs go |
| `dataset.root` | required | raw dataset folder; needed only by extraction and visualization |
| `dataset.concept_subset` | `null` | named concept subset (`cbm112`); set `model.num_attributes` to match |
| `cache.root` | `cache` | folder holding the feature caches |
| `cache.bbox_crop` | `true` | crop to the padded object box before extraction |
| `cache.resolution` | 512 | input size; the patch grid is `resolution / 16` |
| `model.num_parts` | 12 | part queries; must equal the number of parts in the concept map |
| `model.spatial_prior` | `false` | learnable Gaussian prior on part attention, initialized at mean keypoints |
| `model.prior_sigma_init` | 5.0 | initial prior width in patches |
| `model.patch_grid` | 32 | must equal `cache.resolution / 16` |
| `trainer.mode` | `joint` | `joint`, or `sequential` (freeze concepts in Stage 2) |
| `trainer.fg_target` | `bbox` | `bbox`, or `pca_prior` for the unsupervised foreground target |
| `trainer.alignment_target` | `merged_gt` | `merged_gt` keypoints, or `pseudo_keypoints` |
| `trainer.alignment_fraction` | 1.0 | fraction of training images whose keypoints supervise alignment |
| `trainer.stage1.*`, `trainer.stage2.*` | | epochs, learning rates, and loss weights (`concept`, `fg`, `alignment`, `entropy`, `cls`); a weight of 0 disables that loss |
| `logging.use_wandb` | `false` | mirror metrics to Weights & Biases (`uv sync --extra wandb`) |

Paths in configs are never absolute. `cache.root` and `output_dir` are relative to the working directory, and `dataset.root` has no default, so a machine-specific path never ends up in the repository.

## 9. Reproducing the paper

Each paper table has a manifest in `experiments/manifests/`. A manifest row gives a run id, a config, the seeds, and any overrides, separated by tabs. The runner trains each run, evaluates it on test, builds pseudo-keypoints when a config needs them, and skips finished steps, so it can be restarted after an interruption. A failed run is reported at the end and does not stop the others.

```bash
uv run python experiments/run.py experiments/manifests/main.tsv        # Table 1, 16 runs
uv run python experiments/run.py experiments/manifests/budget.tsv      # Table 2 and Figure 2a, 18 runs
uv run python experiments/run.py experiments/manifests/sequential.tsv  # Table 3, 3 runs

uv run python analysis/consolidate.py      # results/tables.md and results/summary.json
uv run python analysis/plot_budget.py      # results/alignment_budget.png (Figure 2a)
uv run python analysis/visualize_budget_grid.py --index 380 dataset.root=$HOME/data/CUB_200_2011
```

Runs land in `outputs/<manifest>/<id>/seed<seed>/`. Use `--list` to see the numbered runs, `--run N` to execute one, `--dry-run` to print the commands, and trailing `key=value` arguments (such as `cache.root=...`) to apply an override to every run.

On a Slurm cluster, submit a manifest as an array with one task per run. Partition, account, and GPU type are passed to `sbatch` rather than stored in the repository:

```bash
N=$(uv run python experiments/run.py experiments/manifests/budget.tsv --list | wc -l)
sbatch --array=0-$((N-1)) --partition=<partition> --gres=gpu:1 --time=00:45:00 \
    experiments/slurm_array.sbatch experiments/manifests/budget.tsv
```

Slurm is not required. The `run.py` commands above already run every row of a manifest in order on one GPU. On a machine with several GPUs, `experiments/run_local.sh` gives each GPU its own share of the runs, so they run in parallel:

```bash
bash experiments/run_local.sh experiments/manifests/budget.tsv            # every GPU nvidia-smi lists
GPUS=0,1 bash experiments/run_local.sh experiments/manifests/main.tsv     # only GPUs 0 and 1
```

Each run writes its log to `logs/<manifest>_<index>.log`. Trailing `key=value` arguments are passed to every run, as with `run.py`. Finished steps are skipped, so after a failure you can rerun the same command and only the missing runs will execute. With one GPU this is the same as calling `run.py` directly.

Retraining is deterministic on a given GPU and software stack. Rerunning `boxfree_prior_kp` seed 0 reproduced the original run's loss at every epoch and every test metric exactly. Different GPUs or library versions can shift results slightly, and the three-seed spread of the headline model (about 0.1 top-1 and 0.4 pointing) is a fair yardstick.

## 10. Adapting PF-CBM to another dataset

The model itself is dataset-agnostic. What ties this repository to CUB is a small set of definitions:

| What | CUB implementation |
|---|---|
| Dataset reader | `src/pfcbm/data/cub200.py` (`CUB200Dataset`) |
| Part vocabulary, and how raw keypoints map onto it | `src/pfcbm/data/symmetric_kp.py`: 15 raw keypoints, left/right eye, leg, and wing averaged into 12 parts |
| Concept-to-part map | `src/pfcbm/data/cub200_concept_part_map.csv`, loaded and validated by `src/pfcbm/data/concept_part_map.py` |
| Named concept subsets | `src/pfcbm/data/concept_subsets.py` (`cbm112`) |
| Dispatch by `dataset.name` | `src/pfcbm/data/factory.py` |
| Settings | `src/pfcbm/configs/base.yaml` (`dataset`, `model.num_attributes`, `num_classes`, `num_parts`) |

### 10.1 Steps

1. **Write a dataset class.** Subclass `ConceptDataset` (`src/pfcbm/data/base.py`) with `split` in `train`, `val`, `test`. It must provide `concept_names` and `class_names` lists, `__len__`, and per index:
   - `get_image` (a PIL image)
   - `get_concept_labels` (`[C]` int8, 0 or 1)
   - `get_concept_certainty` (`[C]` int8, 0 to 4, see 10.4)
   - `get_class_label` (int)
   - `get_bbox` (`(x1, y1, x2, y2)` in pixels; return the full image if you have no boxes)
   - `get_part_keypoints` (`[K, 3]` float array of `(x, y, visible)` in pixels, in a fixed part order; return all zeros if you have none)
   - `get_image_id` (int)

   Use `cub200.py` as the template. It also shows a seeded, class-stratified validation split.
2. **Define the part vocabulary.** Choose `P` parts (the names the concept map will use) and write a function that turns the dataset's `K` raw keypoints into `[N, P, 3]` part anchors. CUB averages bilateral pairs; for a dataset whose keypoints already are the parts, this is the identity. Parts can also have no keypoint at all (see 10.5).
3. **Write the concept-to-part CSV** (10.2) next to `cub200_concept_part_map.csv`.
4. **Register the dataset** by adding a branch for your `dataset.name` to each function in `src/pfcbm/data/factory.py`, returning your dataset class, your CSV loaded as `{concept_idx: part_name or None}`, and your `{part_name: index}`.
5. **Swap in your part-anchor function where CUB's is called directly.** At present the CUB merge (`merge_symmetric_keypoints`) and part names (`MERGED_PART_NAMES`) are imported directly in `src/pfcbm/training/trainer.py` (`compute_mean_keypoints`, `Trainer._init_alignment_targets`), `scripts/evaluate.py`, `scripts/visualize_grounding.py`, and `scripts/build_pseudo_keypoints.py`. Replace those calls with your function, or route them through `factory.py` as in step 4. The loader in `concept_part_map.py` validates part names against the CUB vocabulary, so give your loader your own part list.
6. **Add a config** that sets `dataset.name`, `model.num_attributes` (C), `model.num_classes`, and `model.num_parts` (P). Keep `model.patch_grid` equal to `cache.resolution / 16`.
7. **Extract features, then train**, exactly as in sections 5 and 6.

### 10.2 Concept-to-part CSV format

One row per concept, with a header:

```csv
concept_idx,attribute_name,part_name,is_global
0,has_bill_shape::curved_(up_or_down),beak,0
1,has_bill_shape::dagger,beak,0
...
218,has_size::large_(16_-_32_in),None,1
```

| Column | Rule |
|---|---|
| `concept_idx` | 0-based, dense (0 to C-1 with no gaps), in the same order as `dataset.concept_names` and the columns of the concept labels |
| `attribute_name` | the concept name; kept for auditing |
| `part_name` | exactly one name from your part vocabulary, or the literal string `None` for a global concept |
| `is_global` | 1 when `part_name` is `None`, else 0; informational, the loader reads only `concept_idx` and `part_name` |

Extra columns (for example a `rationale` or `reviewer` column) are ignored by the loader, which makes it easy to keep review notes in the same file. On load, the indices must be dense and every part name must be in the vocabulary, otherwise loading fails with an error naming the bad row.

For reference, CUB maps its 312 attributes to 12 parts (tail 40, wing 39, back 34, belly 34, beak 27, crown 26, breast 19, eye 14, forehead 15, leg 15, nape 15, throat 15) plus 19 global concepts.

### 10.3 Assigning concepts to parts, and what "global" means

The routing is a hard constraint. A part-routed concept is predicted only from the token of its part, so its prediction can depend only on what that part's attention looks at. A few rules of thumb:

- Assign a concept to the part where a person would look to judge it. `has_crown_color::red` goes to `crown`; CUB's `has_primary_color::*` goes to `wing`, where most of the plumage is visible.
- Mark a concept as global (`None`) only if it describes the whole object and cannot be judged from one region. In CUB, the 19 global concepts are `has_size::*` and `has_shape::*`. All global concepts read from one global token that attends over the whole foreground with no spatial prior.
- Broad region names in the concept text usually map to the part covering most of that region. In CUB, `upperparts_color` goes to `back`, `underparts_color` to `belly`, and `head_pattern` to `crown`.
- Avoid parts that very few concepts use or that are rarely visible. Their queries get little training signal.
- If concept names carry the part in a consistent pattern, as CUB's `has_<part>_<property>::<value>` names do, a short list of substring rules gets most of the way. `build_concept_part_map_from_names` in `concept_part_map.py` and `scripts/build_concept_part_map.py` do this for CUB. Whatever produced the first draft, review every row by hand before training, and commit the CSV.

### 10.4 Concept labels and certainty

Concept supervision is weighted per image and per concept by a certainty code from 0 to 4. The loss weight is `(certainty - 1) / 3`:

| Certainty | Meaning (CUB) | Loss weight |
|---|---|---|
| 0 | missing label | ignored |
| 1 | not visible | 0 (contributes nothing) |
| 2 | guessing | 1/3 |
| 3 | probably | 2/3 |
| 4 | definitely | 1 |

If your labels have no certainty, use 4 for every labeled entry and 0 for unknowns. If labels come from a model (10.6), mapping its confidence onto 2 to 4 lets the loss trust confident labels more.

### 10.5 Datasets without keypoints or boxes

- **No boxes:** return the full image from `get_bbox`, extract with a full-image config (`cache.bbox_crop: false`), and train with `trainer.fg_target: pca_prior`, the unsupervised foreground target used by the `boxfree` configs.
- **Keypoints for some images:** return zeros with `visible = 0` where they are missing. The alignment loss and the prior means use only visible keypoints. The annotation-budget results show that a small annotated fraction already gives most of the grounding (pointing rose from 8% with no alignment to 53% at 0.5% of the images and 66% at 5%).
- **No keypoints at all:** set the alignment weights to 0 (`trainer.stage1.alignment` and `trainer.stage2.alignment`) and leave `model.spatial_prior: false`, as in the `boxfree` config. Expect weak grounding, since without any anchor the part queries have no reason to specialize to named parts. The pseudo-keypoint route (`build_pseudo_keypoints.py`) can replace ground truth, but it names the prototype slots by matching them to ground-truth keypoints. Without any ground truth you must name the slots yourself, for example by looking at their attention maps or with a VLM (10.6).

### 10.6 Using LLMs and VLMs to build the concept layer

Language and vision-language models can speed up three steps. Their output is a draft, and the training data should be what a person has checked.

**Drafting the concept vocabulary and part map with an LLM.** Give the model the class list, your part vocabulary, and the output format, and ask for visual concepts that can be judged from a single region. A prompt that works well:

```text
You are helping build a concept bottleneck model for <domain>, for example fine-grained
classification of <N> aircraft types from photographs.

Parts (use these names exactly): fuselage, nose, cockpit, wing, engine, tail_fin,
landing_gear.

Task: propose visual attributes an expert would use to tell these classes apart. Each
attribute must be visible in a photo, binary (present or absent), and judgeable by
looking at one part. Attributes that describe the whole object (overall size, overall
silhouette) are global; give them part_name None.

Return only CSV with the header concept_idx,attribute_name,part_name,is_global,rationale.
Number concept_idx from 0 without gaps. Name attributes as has_<part>_<property>::<value>.

Classes:
<class list>
```

Next, review the draft. Delete concepts that are not visual (habitat, behaviour, provenance), that duplicate others, or that are class names in disguise ("looks like a Boeing 747"), since those leak the label into the bottleneck. Check that each part has enough concepts, and keep the `rationale` column as a record of the review.

**Labelling concepts per image with a VLM**, when the dataset has class labels but no concept labels. Ask a VLM, image by image, whether each concept is present, and record its answer and confidence. A cheaper alternative is to have an expert or an LLM state which concepts each class has, and copy the class-level vector to every image of that class. That is reliable for fixed traits and wrong for traits that vary within a class. Either way:

- store the answers as labels plus certainty (10.4), for example 4 for a confident answer, 2 or 3 for a hedged one, and 0 where the model could not tell;
- hand-label a random sample of a few hundred images, measure per-concept agreement, and drop or fix concepts where the model is unreliable;
- keep the VLM's prompt, model version, and decoding settings next to the labels, so the labels can be regenerated.

**Naming pseudo-part slots with a VLM.** With no keypoints, `build_pseudo_keypoints.py` produces `P` prototype slots without names. Render a few images with each slot's attention or patch assignment highlighted, ask a VLM which part of the object is highlighted, and use the majority answer to order the slots to match your part vocabulary.

## 11. Layout

```
src/pfcbm/
  configs/          Hydra configs (base.yaml plus one file per condition)
  data/             CUB reader, feature cache, keypoint merge, concept-part map, pseudo-keypoints
  models/           foreground gate, part attention, global token, attribute heads, PF-CBM
  training/         two-stage trainer, PCA foreground prior
  evaluation/       accuracy, concept metrics, pointing, mutual information, interventions
  losses.py         concept, foreground, alignment, and entropy losses
  experiment.py     config loading, cache and model construction shared by all scripts
scripts/            extract_features, train, evaluate, calibrate, build_pseudo_keypoints,
                    visualize_grounding, build_concept_part_map
experiments/        run.py, manifests/, slurm_array.sbatch, run_local.sh
analysis/           consolidate, plot_budget, visualize_budget_grid
tests/
```

