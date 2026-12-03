"""Paired comparison of two training conditions (default CoD vs KD) across all ten seeds.

Seeds 0-4 come from the teammate's committed results (results/generator_suite),
seeds 5-9 from our rerun with the same configs (metrics and run records copied from
runs/generator_suite to analysis/data/generator_suite_seeds5-9).
Comparisons are paired by seed: all conditions of the same seed share the same
sampled anchors, so their difference removes the seed's anchor luck.
diff = accuracy(A) - accuracy(B), in points.

Outputs (analysis/output/<A>_vs_<B>_10seeds/):
  per_seed.csv        one row per generator x dataset x seed with both accuracies and diff
  by_cell.csv         generator x dataset: mean diff, 95% bootstrap CI, seeds with diff < 0 / > 0
  by_generator.csv    generator: mean over datasets, CI, seed-set split (0-4 vs 5-9)
  fig_<A>_minus_<B>_10seeds.png

Usage:
  python analysis/cod_vs_kd_10seeds.py                          # CoD vs KD
  python analysis/cod_vs_kd_10seeds.py --a diverse_8 --b random_8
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
GENERATOR_NAMES = {"phi35_mini": "Phi-3.5-mini", "qwen25_15b": "Qwen2.5-1.5B",
                   "qwen25_3b": "Qwen2.5-3B", "smollm2_17b": "SmolLM2-1.7B"}
DATASETS = ["amazon", "cola", "imdb", "sst2", "yelp", "sentiment140"]
DATASET_NAMES = {"amazon": "Amazon", "cola": "CoLA", "imdb": "IMDB", "sst2": "SST-2",
                 "yelp": "Yelp", "sentiment140": "Sentiment140"}
SOURCES = [("results/generator_suite", range(0, 5), "0-4"),
           ("analysis/data/generator_suite_seeds5-9", range(5, 10), "5-9")]
BLUE, RED, GRAY, INK, INK_2 = "#257DE0", "#EC4647", "#8C8C8C", "#000000", "#444444"
N_BOOT = 10000
LABELS = {"kd": "KD", "cod": "CoD", "random_8": "random_8", "diverse_8": "diverse_8"}


def read_accuracy(root: Path, generator: str, dataset: str, seed: int, condition: str):
    path = root / generator / dataset / "k32" / f"seed{seed}" / condition / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["accuracy"] * 100


def per_seed_table(base: Path, a: str, b: str) -> pd.DataFrame:
    rows = []
    for root, seeds, seed_set in SOURCES:
        for g in GENERATORS:
            for ds in DATASETS:
                for s in seeds:
                    va = read_accuracy(base / root, g, ds, s, a)
                    vb = read_accuracy(base / root, g, ds, s, b)
                    rows.append({"generator": g, "dataset": ds, "seed": s, "seed_set": seed_set, a: va, b: vb,
                                 "diff": None if va is None or vb is None else va - vb})
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator):
    if len(values) < 2:
        return (np.nan, np.nan)
    means = rng.choice(values, size=(N_BOOT, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarize(df: pd.DataFrame):
    rng = np.random.default_rng(0)
    paired = df.dropna(subset=["diff"])
    cells = []
    for (g, ds), part in paired.groupby(["generator", "dataset"]):
        d = part["diff"].to_numpy()
        lo, hi = bootstrap_ci(d, rng)
        cells.append(dict(generator=g, dataset=ds, n_seeds=len(d), mean_diff=d.mean(), ci_low=lo, ci_high=hi,
                          seeds_negative=int((d < 0).sum()), seeds_positive=int((d > 0).sum()),
                          mean_0_4=part.loc[part.seed_set == "0-4", "diff"].mean(),
                          mean_5_9=part.loc[part.seed_set == "5-9", "diff"].mean()))
    by_cell = pd.DataFrame(cells)

    gens = []
    for g, part in paired.groupby("generator"):
        # Generator mean = average over datasets of per-dataset means (each dataset weighs equally).
        # CI resamples seeds within each dataset, then averages over datasets.
        boot = np.zeros(N_BOOT)
        for _, cell in part.groupby("dataset"):
            d = cell["diff"].to_numpy()
            boot += rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
        boot /= part["dataset"].nunique()
        cell_means = by_cell[by_cell.generator == g]
        gens.append(dict(generator=g, mean_diff=cell_means["mean_diff"].mean(),
                         ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                         mean_0_4=cell_means["mean_0_4"].mean(), mean_5_9=cell_means["mean_5_9"].mean(),
                         datasets_negative=int((cell_means["mean_diff"] < 0).sum()),
                         runs=len(part), runs_negative=int((part["diff"] < 0).sum())))
    return by_cell, pd.DataFrame(gens)


def figure(by_cell: pd.DataFrame, by_gen: pd.DataFrame, out: Path, a: str, b: str):
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 14, "axes.edgecolor": "#999999",
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.6), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(DATASETS))[::-1]
    for ax, g in zip(axes, GENERATORS):
        cell = by_cell[by_cell.generator == g].set_index("dataset").reindex(DATASETS)
        for yi, (ds, r) in zip(y, cell.iterrows()):
            color = BLUE if r.ci_low > 0 else RED if r.ci_high < 0 else GRAY
            ax.plot([r.ci_low, r.ci_high], [yi, yi], color=color, linewidth=2.5, solid_capstyle="round")
            ax.plot(r.mean_diff, yi, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        gm = by_gen.set_index("generator").loc[g]
        ax.axvline(0, color=INK_2, linewidth=1.2)
        mean_label = f"{gm.mean_diff:+.1f}".replace("-", "−")
        ax.set_title(f"{GENERATOR_NAMES[g]}\nmean {mean_label}", fontsize=15)
        ax.set_yticks(y, [DATASET_NAMES[d] for d in DATASETS])
        ax.grid(axis="x", color="#E5E5E5")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    lo = min(-50, np.floor(by_cell.ci_low.min() / 10) * 10)
    hi = max(15, np.ceil(by_cell.ci_high.max() / 10) * 10)
    for ax in axes:
        ax.set_xlim(lo, hi)
    la, lb = LABELS.get(a, a), LABELS.get(b, b)
    fig.supxlabel(f"{la} minus {lb} accuracy (points), mean of 10 seeds with 95% bootstrap CI", fontsize=14, y=-0.02)
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=2.5) for c in (RED, GRAY, BLUE)]
    fig.legend(handles, [f"{la} worse than {lb} (CI below 0)", "Unclear (CI crosses 0)", f"{la} better than {lb} (CI above 0)"],
               ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=13)
    fig.savefig(out / f"fig_{a}_minus_{b}_10seeds.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=".", type=Path, help="repository root")
    parser.add_argument("--a", default="cod", help="condition A (diff = A - B)")
    parser.add_argument("--b", default="kd", help="condition B")
    parser.add_argument("--output", type=Path, help="default: analysis/output/<A>_vs_<B>_10seeds")
    args = parser.parse_args()
    args.output = args.output or Path(f"analysis/output/{args.a}_vs_{args.b}_10seeds")
    args.output.mkdir(parents=True, exist_ok=True)
    df = per_seed_table(args.base, args.a, args.b)
    by_cell, by_gen = summarize(df)
    df.to_csv(args.output / "per_seed.csv", index=False)
    by_cell.to_csv(args.output / "by_cell.csv", index=False)
    by_gen.to_csv(args.output / "by_generator.csv", index=False)
    figure(by_cell, by_gen, args.output, args.a, args.b)
    pd.set_option("display.width", 200)
    print("Missing pairs:", int(df["diff"].isna().sum()), "of", len(df))
    print(df[df["diff"].isna()][["generator", "dataset", "seed"]].to_string(index=False))
    print(by_gen.round(2).to_string(index=False))
    print(by_cell.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
