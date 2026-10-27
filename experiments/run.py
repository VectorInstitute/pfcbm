#!/usr/bin/env python3
"""Run the experiments listed in a manifest: train, then evaluate on test.

A manifest is a tab-separated file with one condition per line::

    <id>  <config>  <seeds, comma-separated>  [<override> ...]

Each (row, seed) becomes one run with output directory
``<outputs>/<manifest name>/<id>/seed<seed>``. Finished steps are skipped
(``final.pt`` for training, ``eval_test.json`` for evaluation), so the
command can be re-issued after an interruption. Pseudo-keypoints are built on
first use for configs that need them.

Usage::

    python experiments/run.py experiments/manifests/main.tsv             # all runs, in order
    python experiments/run.py experiments/manifests/main.tsv --list      # numbered runs
    python experiments/run.py experiments/manifests/main.tsv --run 3     # one run (Slurm array)
    python experiments/run.py experiments/manifests/main.tsv cache.root=/data/cache

Trailing ``key=value`` arguments are applied to every run.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from pfcbm import experiment
from pfcbm.data.cache import pseudo_keypoints_path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@dataclass
class Run:
    id: str
    config: str
    seed: int
    overrides: list[str]
    output_dir: str


def read_manifest(path: Path, outputs: str) -> list[Run]:
    runs = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        run_id, config, seeds = fields[:3]
        overrides = shlex.split(fields[3]) if len(fields) > 3 else []
        for seed in seeds.split(","):
            out = os.path.join(outputs, path.stem, run_id, f"seed{seed}")
            runs.append(Run(run_id, config, int(seed), overrides, out))
    return runs


def call(args: list[str], dry_run: bool) -> None:
    print("+", shlex.join(args), flush=True)
    if not dry_run:
        subprocess.run(args, check=True)


def execute(run: Run, extra: list[str], dry_run: bool) -> None:
    overrides = run.overrides + extra
    cfg = experiment.load_config(run.config, overrides)
    tag = cfg.trainer.pseudo_keypoints.tag
    if tag is not None and not os.path.exists(
        pseudo_keypoints_path(experiment.cache_directory(cfg), "train", str(tag))
    ):
        call([sys.executable, str(SCRIPTS / "build_pseudo_keypoints.py"),
              "--config", run.config, *overrides], dry_run)

    if not os.path.exists(os.path.join(run.output_dir, "final.pt")):
        call([sys.executable, str(SCRIPTS / "train.py"), "--config-name", run.config,
              f"seed={run.seed}", f"output_dir={run.output_dir}", *overrides], dry_run)
    if not os.path.exists(os.path.join(run.output_dir, "eval_test.json")):
        call([sys.executable, str(SCRIPTS / "evaluate.py"), "--run-dir", run.output_dir],
             dry_run)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("overrides", nargs="*", help="key=value applied to every run")
    p.add_argument("--outputs", default="outputs", help="root for run directories")
    p.add_argument("--run", type=int, help="execute only this run index (see --list)")
    p.add_argument("--list", action="store_true", help="print numbered runs and exit")
    p.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = p.parse_args()

    runs = read_manifest(args.manifest, args.outputs)
    if args.list:
        for i, r in enumerate(runs):
            print(f"{i}\t{r.id}\tseed{r.seed}\t{r.config}\t{' '.join(r.overrides)}")
        return
    failed = []
    for r in [runs[args.run]] if args.run is not None else runs:
        try:
            execute(r, args.overrides, args.dry_run)
        except subprocess.CalledProcessError:
            print(f"FAILED {r.output_dir}", flush=True)
            failed.append(r.output_dir)
    if failed:
        sys.exit(f"{len(failed)} run(s) failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
