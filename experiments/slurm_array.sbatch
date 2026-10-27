#!/usr/bin/env bash
# Run one manifest as a Slurm array, one task per run.
#
# Cluster settings (partition, account, GPU type, time) are deliberately not
# set here; pass them to sbatch. Submit from the repository root:
#
#   N=$(python experiments/run.py experiments/manifests/budget.tsv --list | wc -l)
#   sbatch --array=0-$((N-1)) --partition=<p> --gres=gpu:1 --time=00:45:00 \
#       experiments/slurm_array.sbatch experiments/manifests/budget.tsv [key=value ...]
#
# The job runs in the submission directory with the repository's .venv.
#SBATCH --job-name=pfcbm
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail

manifest="$1"; shift
.venv/bin/python experiments/run.py "$manifest" --run "${SLURM_ARRAY_TASK_ID}" "$@"
