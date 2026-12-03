"""How close are the CFEs to the teacher's decision boundary? Measured with the logit margin.

The teacher's probability p saturates (p = 0.9998 and p = 0.99999 look the same), so this
uses the logit margin d instead:
  d = logit(training label) - logit(other label);  p = 1 / (1 + exp(-d));  d = 0 is the boundary.
  d > 0: the teacher agrees with the label the CFE is trained with (the rewrite "flipped").
  d < 0: the teacher still puts the CFE in the anchor's class.
  |d| = distance from the boundary. |d| < 1 means 0.27 < p < 0.73.

The same margin is computed for the real anchor sentences (with their own gold label), so
CFEs can be compared with ordinary training sentences.

Movement: on the axis "towards the CFE's label", the anchor starts at
  start = anchor's margin with respect to the CFE label
and the CFE ends at end = d. end - start is how far the rewrite pushed the teacher.

Input: cfe_rows.csv and runs.csv written by analysis/cfe_quality.py (seeds 0-9 run).
Outputs (analysis/output/cfe_margin_seeds0-9/):
  margin_by_generator.csv, margin_by_generator_dataset.csv, correlations.csv,
  fig_margin_hist.png, fig_margin_move.png

Usage:
  python analysis/cfe_margin.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

GENERATORS = ["phi35_mini", "qwen25_15b", "qwen25_3b", "smollm2_17b"]
GENERATOR_NAMES = {"phi35_mini": "Phi-3.5-mini", "qwen25_15b": "Qwen2.5-1.5B",
                   "qwen25_3b": "Qwen2.5-3B", "smollm2_17b": "SmolLM2-1.7B"}
POS, NEG, GRAY, INK, INK_2, GRID = "#257DE0", "#EC4647", "#8C8C8C", "#000000", "#444444", "#E5E5E5"
NEAR = 1.0  # |d| below this counts as near the boundary (0.27 < p < 0.73)


def load(src: Path):
    cfe = pd.read_csv(src / "cfe_rows.csv")
    runs = pd.read_csv(src / "runs.csv")
    # Anchor margin with respect to the CFE's training label (binary tasks).
    same = cfe["cfe_label"] == cfe["anchor_label"]
    cfe["start"] = np.where(same, cfe["anchor_margin"], -cfe["anchor_margin"])
    cfe["move"] = cfe["margin"] - cfe["start"]
    cfe["abs_margin"] = cfe["margin"].abs()
    return cfe, runs


def describe(frame: pd.DataFrame, col: str) -> dict:
    d = frame[col]
    return dict(n=len(d), median_d=d.median(), median_abs_d=d.abs().median(),
                share_agree=(d > 0).mean(), share_near=(d.abs() < NEAR).mean(),
                share_within_2=(d.abs() < 2).mean(), share_far_agree=(d > 4).mean(),
                share_far_disagree=(d < -4).mean())


def tables(cfe: pd.DataFrame):
    cod = cfe[cfe["condition"] == "cod"]
    anchors = cod.drop_duplicates(["generator", "dataset", "seed", "anchor_id"])
    rows = [dict(group="real sentences (anchors)", **describe(anchors, "anchor_margin"))]
    for g in GENERATORS:
        part = cod[cod["generator"] == g]
        rows.append(dict(group=GENERATOR_NAMES[g], **describe(part, "margin"),
                         median_start=part["start"].median(), median_move=part["move"].median()))
    by_gen = pd.DataFrame(rows)
    by_gen_ds = cod.groupby(["generator", "dataset"]).agg(
        median_anchor_d=("anchor_margin", "median"), median_cfe_d=("margin", "median"),
        median_move=("move", "median"), share_near=("abs_margin", lambda s: (s < NEAR).mean()),
    ).reset_index()
    return by_gen, by_gen_ds


def correlations(cfe: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Does a run whose CFEs sit closer to the boundary do better than KD?"""
    keys = ["generator", "dataset", "seed", "condition"]
    per_run = cfe.groupby(keys).agg(mean_d=("margin", "mean"),
                                    near_share=("abs_margin", lambda s: (s < NEAR).mean()),
                                    within2_share=("abs_margin", lambda s: (s < 2).mean()),
                                    mean_move=("move", "mean")).reset_index()
    per_run = per_run.merge(runs[keys + ["delta_vs_kd"]], on=keys).dropna(subset=["delta_vs_kd"])
    rows = []
    for condition in ("cod", "random_8", "diverse_8"):
        sub = per_run[per_run["condition"] == condition]
        for x in ("mean_d", "near_share", "within2_share", "mean_move"):
            rho, p = stats.spearmanr(sub[x], sub["delta_vs_kd"])
            cell = sub.groupby(["generator", "dataset"])
            xw = sub[x] - cell[x].transform("mean")
            yw = sub["delta_vs_kd"] - cell["delta_vs_kd"].transform("mean")
            rho_w, p_w = stats.spearmanr(xw, yw)
            rows.append(dict(condition=condition, predictor=x, n_runs=len(sub), rho=rho, p=p,
                             within_cell_rho=rho_w, within_cell_p=p_w))
    return pd.DataFrame(rows)


def style():
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "axes.edgecolor": "#999999",
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def fig_hist(cfe: pd.DataFrame, out: Path):
    """One histogram row per group: where the sentences sit on the teacher's d axis."""
    style()
    cod = cfe[cfe["condition"] == "cod"]
    anchors = cod.drop_duplicates(["generator", "dataset", "seed", "anchor_id"])
    groups = [("Real sentences", anchors["anchor_margin"])] + \
             [(GENERATOR_NAMES[g] + " CFEs", cod.loc[cod["generator"] == g, "margin"]) for g in GENERATORS]
    lim, width = 12, 0.5
    edges = np.arange(-lim, lim + width, width)
    fig, axes = plt.subplots(len(groups), 1, figsize=(12.0, 9.6), sharex=True, gridspec_kw={"hspace": 0.55})
    for ax, (name, d) in zip(axes, groups):
        clipped = d.clip(-lim + 1e-6, lim - 1e-6)
        counts, _ = np.histogram(clipped, bins=edges)
        share = counts / len(d) * 100
        centers = edges[:-1] + width / 2
        colors = [NEG if c < 0 else POS for c in centers]
        ax.axvspan(-NEAR, NEAR, color="#F2F2F2", zorder=0)
        ax.bar(centers, share, width=width * 0.9, color=colors, zorder=2)
        ax.axvline(0, color=INK, linewidth=1.2, zorder=3)
        ax.set_yticks([])
        ax.set_ylim(0, max(share.max() * 1.15, 1))
        clean(ax)
        near = (d.abs() < NEAR).mean() * 100
        agree = (d > 0).mean() * 100
        ax.set_title(name, loc="left", fontsize=15, fontweight="bold", color=INK, pad=4)
        # For CFEs, "teacher agrees with the training label" means the rewrite flipped the class.
        agree_text = f"teacher agrees with label {agree:.0f}%" if name == "Real sentences" else f"flipped {agree:.0f}%"
        ax.set_title(f"near boundary {near:.0f}%     {agree_text}",
                     loc="right", fontsize=13, color=INK_2, pad=4)
    axes[-1].set_xticks(range(-lim, lim + 1, 2))
    axes[-1].set_xlabel("Teacher score difference d  (training label minus other label)\n"
                        "d < 0: teacher disagrees with the label     0 = boundary     d > 0: teacher agrees",
                        fontsize=14, color=INK_2)
    fig.text(0.5, 0.935, "Gray band = near boundary: |d| < 1, i.e. teacher probability between 0.27 and 0.73",
             ha="center", fontsize=13, color=INK_2)
    fig.savefig(out / "fig_margin_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_move(by_gen: pd.DataFrame, out: Path):
    """Median start (anchor) and end (CFE) on the axis towards the CFE's label."""
    style()
    df = by_gen[by_gen["group"] != "real sentences (anchors)"].reset_index(drop=True)
    y = np.arange(len(df))[::-1]
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    ax.axvspan(-NEAR, NEAR, color="#F2F2F2", zorder=0)
    ax.axvline(0, color=INK, linewidth=1.2, zorder=1)
    for yi, r in zip(y, df.itertuples()):
        end_color = POS if r.median_d > 0 else NEG
        ax.annotate("", xy=(r.median_d, yi), xytext=(r.median_start, yi),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, linewidth=2.2, mutation_scale=18,
                                    shrinkA=6, shrinkB=8), zorder=2)
        ax.plot(r.median_start, yi, "o", color=GRAY, markersize=12, markeredgecolor="white",
                markeredgewidth=2, zorder=3)
        ax.plot(r.median_d, yi, "o", color=end_color, markersize=12, markeredgecolor="white",
                markeredgewidth=2, zorder=3)
        ax.text(r.median_start, yi + 0.28, f"{r.median_start:.1f}", ha="center", fontsize=13, color=INK_2)
        ax.text(r.median_d, yi + 0.28, f"{r.median_d:+.1f}".replace("-", "−"), ha="center",
                fontsize=13, fontweight="bold", color=INK)
    ax.set_yticks(y, df["group"], fontsize=15)
    ax.set_xlim(-8, 8)
    ax.set_ylim(-0.6, len(df) - 0.3)
    ax.set_xticks(range(-8, 9, 2))
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    clean(ax)
    ax.text(-7.8, len(df) - 0.45, "← original class", fontsize=13, color=NEG)
    ax.text(7.8, len(df) - 0.45, "target class →", fontsize=13, color=POS, ha="right")
    ax.set_xlabel("Teacher score difference d toward the CFE's label (median)\n"
                  "gray dot = original sentence, colored dot = its rewrite, gray band = near boundary (|d| < 1)",
                  fontsize=14, color=INK_2)
    fig.savefig(out / "fig_margin_move.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="analysis/output/cfe_quality_seeds0-9", type=Path)
    parser.add_argument("--output", default="analysis/output/cfe_margin_seeds0-9", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfe, runs = load(args.input)
    by_gen, by_gen_ds = tables(cfe)
    corr = correlations(cfe, runs)
    by_gen.to_csv(args.output / "margin_by_generator.csv", index=False)
    by_gen_ds.to_csv(args.output / "margin_by_generator_dataset.csv", index=False)
    corr.to_csv(args.output / "correlations.csv", index=False)
    fig_hist(cfe, args.output)
    fig_move(by_gen, args.output)
    pd.set_option("display.width", 220)
    print(by_gen.round(3).to_string(index=False))
    print(by_gen_ds.pivot(index="dataset", columns="generator", values="median_move").round(1))
    print(corr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
