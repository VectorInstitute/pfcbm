#!/usr/bin/env bash
# Run one manifest on the local machine without Slurm, one run per GPU at a time.
#
# `python experiments/run.py <manifest>` already runs every row in order on a
# single GPU. This script spreads the runs over several GPUs instead: worker k
# takes runs k, k+G, k+2G, ... on GPU k, where G is the number of GPUs. Run it
# from the repository root:
#
#   bash experiments/run_local.sh experiments/manifests/budget.tsv [key=value ...]
#   GPUS=0,2 bash experiments/run_local.sh experiments/manifests/main.tsv
#
# GPUS defaults to every GPU that nvidia-smi lists. Finished steps are skipped,
# so the script can be re-issued after an interruption. Each run logs to
# logs/<manifest>_<index>.log.
set -uo pipefail

manifest="$1"; shift
name="$(basename "$manifest" .tsv)"

if [[ -z "${GPUS:-}" ]]; then
    GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)"
fi
IFS=, read -ra gpus <<< "$GPUS"
n_gpus=${#gpus[@]}
n_runs=$(.venv/bin/python experiments/run.py "$manifest" --list | wc -l)
echo "$name: $n_runs runs on GPUs ${GPUS}"

mkdir -p logs
worker() {
    local k="$1" gpu="$2"; shift 2
    local status=0
    for ((i = k; i < n_runs; i += n_gpus)); do
        log="logs/${name}_${i}.log"
        echo "[gpu $gpu] run $i -> $log"
        if ! CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python experiments/run.py \
                "$manifest" --run "$i" "$@" > "$log" 2>&1; then
            echo "[gpu $gpu] run $i FAILED, see $log"
            status=1
        fi
    done
    return "$status"
}

pids=()
for ((k = 0; k < n_gpus; k++)); do
    worker "$k" "${gpus[$k]}" "$@" &
    pids+=($!)
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if ((failed)); then
    echo "$name: some runs failed; rerun this command to retry them"
    exit 1
fi
echo "$name: all runs finished"
