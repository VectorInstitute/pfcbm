#!/usr/bin/env python3
"""Build the paper's result tables from run outputs.

Reads ``<outputs>/<manifest>/<id>/seed*/eval_test.json`` for every row named
below, averages over the seeds present, and writes ``tables.md`` (one
markdown table per paper table, mean or mean±std) and ``summary.json`` (the
same numbers, consumed by ``plot_budget.py``).

Usage::

    python analysis/consolidate.py --outputs outputs --out-dir results
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

# (label, manifest, run id). Labels follow the paper.
TABLE_MAIN = [
    ("Baseline (box + kp)", "main", "box_kp"),
    ("Spatial prior, box, kp align", "main", "box_prior_kp"),
    ("Spatial prior, box, no kp align", "main", "box_prior"),
    ("Box-free + PCA", "main", "boxfree_kp"),
    ("Box-free + tight PCA", "main", "boxfree_tight_kp"),
    ("Box-free + prior, kp align (ours)", "main", "boxfree_prior_kp"),
    ("Box-free + prior, no kp align", "main", "boxfree_prior"),
    ("Ablation: no prior, no kp", "main", "boxfree"),
    ("Replace: pseudo-kp", "main", "boxfree_pseudokp"),
    ("Replace: pseudo-kp tight", "main", "boxfree_tight_pseudokp"),
]
TABLE_BUDGET = [("0", "main", "boxfree_prior")] + [
    (f, "budget", f"af{f}") for f in ("0.005", "0.01", "0.05", "0.10", "0.25", "0.50")
] + [("1.0", "main", "boxfree_prior_kp")]
TABLE_SEQUENTIAL = [
    ("Joint-312", "main", "boxfree_prior_kp"),
    ("Sequential-312", "sequential", "seq_312"),
    ("Joint-112", "sequential", "joint_112"),
    ("Sequential-112", "sequential", "seq_112"),
]

# (column header, result key, scale): percentages are scaled by 100.
COLS_MAIN = [("Top-1", "top1_acc", 100), ("Top-5", "top5_acc", 100),
             ("AUC", "mean_concept_auc", 100), ("Point", "pointing_argmax_acc", 100),
             ("Dist.", "pointing_centroid_dist_mean", 1)]
COLS_BUDGET = [("Top-1", "top1_acc", 100), ("AUC", "mean_concept_auc", 1),
               ("Point", "pointing_argmax_acc", 100), ("Dist.", "pointing_centroid_dist_mean", 1)]
COLS_SEQUENTIAL = [("Top-1", "top1_acc", 100), ("Top-5", "top5_acc", 100),
                   ("C-AUC", "mean_concept_auc", 1), ("C-ECE", "mean_concept_ece", 1),
                   ("MI", "mean_concept_class_mi", 1), ("Point", "pointing_argmax_acc", 100)]


def collect(outputs: Path, manifest: str, run_id: str, seeds: list[int] | None) -> list[dict]:
    results = []
    for path in sorted((outputs / manifest / run_id).glob("seed*/eval_test.json")):
        if seeds is None or int(path.parent.name[4:]) in seeds:
            results.append(json.loads(path.read_text()))
    return results


def stats(results: list[dict], key: str, scale: float) -> dict:
    vals = [r[key] * scale for r in results if r.get(key) is not None]
    return {
        "mean": statistics.mean(vals) if vals else None,
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def build(outputs: Path, rows, cols, seeds=None) -> list[dict]:
    table = []
    for label, manifest, run_id in rows:
        res = collect(outputs, manifest, run_id, seeds)
        table.append({"label": label, "run": f"{manifest}/{run_id}", "n_seeds": len(res),
                      **{key: stats(res, key, scale) for _, key, scale in cols}})
    return table


def to_markdown(title: str, table: list[dict], cols) -> str:
    def cell(s):
        if s["mean"] is None:
            return "missing"
        return f"{s['mean']:.2f}" + (f" ± {s['std']:.2f}" if s["n"] > 1 else "")

    lines = [f"## {title}", "", "| Condition | Seeds | " + " | ".join(c for c, _, _ in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for row in table:
        lines.append(f"| {row['label']} | {row['n_seeds']} | "
                     + " | ".join(cell(row[k]) for _, k, _ in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args()

    tables = {
        "main": (build(args.outputs, TABLE_MAIN, COLS_MAIN), COLS_MAIN,
                 "Table 1: test metrics on CUB-200-2011"),
        "budget": (build(args.outputs, TABLE_BUDGET, COLS_BUDGET), COLS_BUDGET,
                   "Table 2: annotation budget (box-free spatial prior)"),
        # Table 3 compares single runs, so it uses seed 0 only.
        "sequential": (build(args.outputs, TABLE_SEQUENTIAL, COLS_SEQUENTIAL, seeds=[0]),
                       COLS_SEQUENTIAL, "Table 3: joint vs sequential training"),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md = "\n".join(to_markdown(title, t, cols) for t, cols, title in tables.values())
    (args.out_dir / "tables.md").write_text(md)
    (args.out_dir / "summary.json").write_text(
        json.dumps({name: t for name, (t, _, _) in tables.items()}, indent=2))
    print(md)
    print(f"wrote {args.out_dir / 'tables.md'} and {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
