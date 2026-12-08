"""Flip-only CFE selection vs KD and vs the original (unfiltered) selection, seeds 5-9.

The flip-only runs reuse the cached generations and change one setting,
require_teacher_flip=true: only candidates the teacher assigns to the requested
label are eligible, and they are labeled with that prediction. Selection
(1 random per anchor for cod, 3 random or 3 greedy-diverse for random_8 /
diverse_8) and the 32-example budget are unchanged. A cell where an anchor has
too few flipped candidates is infeasible and has no run.

Only dataset x seed cells where all three conditions ran in both versions are
used, so every condition is compared on the same runs. Comparisons are paired
on the same generator x dataset x seed. Generator means average the per-dataset
means; the 95% CI resamples seeds within each dataset.

Outputs (analysis/output/flip_only_seeds5-9/):
  per_run.csv, by_cell.csv, by_generator.csv, table_accuracy.csv, fig_<generator>.png

Usage:
  python analysis/flip_only_compare.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GENERATORS = ["phi35_mini", "qwen25_15b", "qwen25_3b", "smollm2_17b"]
DATASETS = ["amazon", "cola", "imdb", "sst2", "yelp", "sentiment140"]
CONDITIONS = ["cod", "random_8", "diverse_8"]
SEEDS = range(5, 10)
N_BOOT = 10000
LABELS = {"cod": "CoD", "random_8": "random_8", "diverse_8": "diverse_8"}
BLUE, GRAY, INK_2 = "#257DE0", "#8C8C8C", "#444444"


def read_accuracy(root: Path, generator: str, dataset: str, seed: int, condition: str):
    path = root / generator / dataset / "k32" / f"seed{seed}" / condition / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["accuracy"] * 100


def flip_status(root: Path, generator: str):
    path = root / generator / "status.json"
    if not path.exists():
        return {}
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    return {(r["dataset"], r["seed"], r["condition"]): r["status"] for r in runs}


def paired_summary(df: pd.DataFrame, column: str, rng: np.random.Generator):
    rows = []
    for g, part in df.dropna(subset=[column]).groupby("generator"):
        boot, means = np.zeros(N_BOOT), []
        for _, cell in part.groupby("dataset"):
            d = cell[column].to_numpy()
            means.append(d.mean())
            boot += rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
        boot /= len(means)
        rows.append(dict(generator=g, mean_diff=float(np.mean(means)), ci_low=np.percentile(boot, 2.5),
                         ci_high=np.percentile(boot, 97.5), runs=len(part),
                         runs_negative=int((part[column] < 0).sum())))
    return rows


def figure(by_gen: pd.DataFrame, generator: str, path: Path):
    """Difference to KD per condition: original selection vs flip-only selection."""
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "axes.edgecolor": "#999999",
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    part = by_gen[by_gen.generator == generator].set_index(["condition", "comparison"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = np.arange(len(CONDITIONS))[::-1]
    series = (("original - kd", GRAY, "Original selection", 0.17), ("flip_only - kd", BLUE, "Flip-only selection", -0.17))
    for comp, color, _, dy in series:
        for yi, c in zip(y, CONDITIONS):
            r = part.loc[(c, comp)]
            ax.plot([r.ci_low, r.ci_high], [yi + dy] * 2, color=color, linewidth=2.5, solid_capstyle="round")
            ax.plot(r.mean_diff, yi + dy, "o", color=color, markersize=10, markeredgecolor="white", markeredgewidth=1.5)
            label = f"{r.mean_diff:+.1f}".replace("-", "−")
            ax.text(r.ci_high + 0.4, yi + dy, label, va="center", fontsize=14, color="#000000")
    ax.axvline(0, color=INK_2, linewidth=1.2)
    ax.set_yticks(y, [LABELS[c] for c in CONDITIONS], fontsize=16)
    ax.set_ylim(-0.6, len(CONDITIONS) - 0.4)
    ax.set_xlabel("Accuracy minus KD (points), 95% bootstrap CI", fontsize=15)
    ax.grid(axis="x", color="#E5E5E5")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    hi = part.ci_high.max()
    ax.set_xlim(min(-2, np.floor(part.ci_low.min())) - 1, hi + 3)
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=2.5) for _, c, _, _ in series]
    ax.legend(handles, [name for _, _, name, _ in series], ncol=2, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), fontsize=15)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", default="analysis/data/generator_suite_seeds5-9", type=Path)
    parser.add_argument("--flip-only", default="analysis/data/flip_only_seeds5-9", type=Path)
    parser.add_argument("--output", default="analysis/output/flip_only_seeds5-9", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for g in GENERATORS:
        status = flip_status(args.flip_only, g)
        if not status:
            continue
        for ds in DATASETS:
            for s in SEEDS:
                kd = read_accuracy(args.original, g, ds, s, "kd")
                for c in CONDITIONS:
                    flip = read_accuracy(args.flip_only, g, ds, s, c)
                    orig = read_accuracy(args.original, g, ds, s, c)
                    rows.append(dict(generator=g, dataset=ds, seed=s, condition=c,
                                     status=status.get((ds, s, c), "missing"), kd=kd, original=orig,
                                     flip_only=flip,
                                     flip_minus_kd=None if flip is None or kd is None else flip - kd,
                                     orig_minus_kd=None if orig is None or kd is None else orig - kd,
                                     flip_minus_orig=None if flip is None or orig is None else flip - orig))
    df = pd.DataFrame(rows)
    df.to_csv(args.output / "per_run.csv", index=False)

    complete = df.dropna(subset=["flip_only", "original", "kd"])
    sizes = complete.groupby(["generator", "dataset", "seed"]).condition.transform("size")
    ran = complete[sizes == len(CONDITIONS)]
    by_cell = (ran.groupby(["generator", "condition", "dataset"])
               [["kd", "original", "flip_only", "flip_minus_kd", "orig_minus_kd", "flip_minus_orig"]]
               .mean().round(2))
    by_cell["runs"] = ran.groupby(["generator", "condition", "dataset"]).size()
    by_cell.to_csv(args.output / "by_cell.csv")

    rng = np.random.default_rng(0)
    out = []
    for c in CONDITIONS:
        part = ran[ran.condition == c]
        feasible = df[df.condition == c].groupby("generator").apply(
            lambda x: f"{int(x.flip_only.notna().sum())}/{int(x.original.notna().sum())}", include_groups=False)
        for col, name in (("flip_minus_kd", "flip_only - kd"), ("orig_minus_kd", "original - kd"),
                          ("flip_minus_orig", "flip_only - original")):
            for r in paired_summary(part, col, rng):
                out.append(dict(condition=c, comparison=name, feasible=feasible[r["generator"]], **r))
    by_gen = pd.DataFrame(out)
    by_gen.to_csv(args.output / "by_generator.csv", index=False)
    for g in by_gen.generator.unique():
        figure(by_gen, g, args.output / f"fig_{g}.png")

    # Mean accuracy (mean over datasets of per-dataset means) on the shared runs.
    table = []
    for g, part in ran.groupby("generator"):
        kd = part[part.condition == "cod"].groupby("dataset").kd.mean().mean()
        for version in ("original", "flip_only"):
            row = dict(generator=g, selection=version, runs=len(part) // len(CONDITIONS), kd=kd)
            for c in CONDITIONS:
                row[c] = part[part.condition == c].groupby("dataset")[version].mean().mean()
            table.append(row)
    table = pd.DataFrame(table).round(1)
    table.to_csv(args.output / "table_accuracy.csv", index=False)
    print(table.to_string(index=False))
    pd.set_option("display.width", 200)
    print(by_gen.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
