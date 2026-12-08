"""Slide figures for the CFE quality analysis.

Reads the CSVs written by analysis/cfe_quality.py and writes PNG charts sized
for a 16:9 slide. Black and white only; every bar carries a value label so color never
encodes meaning alone.

Usage:
  python analysis/cfe_quality_figures.py --input analysis/output/cfe_quality_seeds0-4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GENERATOR_ORDER = ["phi35_mini", "qwen25_15b", "qwen25_3b", "smollm2_17b"]
GENERATOR_NAMES = {
    "qwen25_15b": "Qwen2.5-1.5B",
    "smollm2_17b": "SmolLM2-1.7B",
    "qwen25_3b": "Qwen2.5-3B",
    "phi35_mini": "Phi-3.5-mini",
}
SURFACE = "#FFFFFF"      # plain white, to sit on a white slide or report page
INK = "#000000"
INK_2 = "#444444"
GRID = "#E5E5E5"
BASELINE = "#999999"
POS = "#257DE0"          # blue: bars at or above zero
NEG = "#EC4647"          # red: bars below zero
# Diverging ramp for the probability bins: red (teacher disagrees) to blue (agrees).
RAMP = ["#EC4647", "#F5A8A8", "#9DC8F7", "#257DE0"]
RAMP_WHITE_TEXT = {"#EC4647", "#257DE0"}

plt.rcParams.update({
    "font.family": "Segoe UI",
    "font.size": 15,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def signed(v: float) -> str:
    """Signed number with a typographic minus."""
    return f"{v:+.1f}".replace("-", "−")


def style_axis(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def flip_rate_and_outcome(by_gen: pd.DataFrame, out: Path):
    """Two panels, one scale each: flip rate (left) and CoD - KD (right)."""
    df = by_gen.set_index("generator").loc[GENERATOR_ORDER].reset_index()
    names = [GENERATOR_NAMES[g] for g in df["generator"]]
    y = range(len(df))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 6.4), gridspec_kw={"wspace": 0.08})

    a.barh(list(y), df["flip_rate"] * 100, color=POS, height=0.56)
    for yi, v in zip(y, df["flip_rate"] * 100):
        a.text(v + 1.5, yi, f"{v:.0f}%", va="center", color=INK, fontsize=16, fontweight="bold")
    a.set_xlim(0, 105)
    a.set_yticks(list(y), names, fontsize=16)
    a.set_xlabel("CFEs the teacher agrees\nare flipped (%)", fontsize=15)
    style_axis(a)

    vals = df["cod_minus_kd"]
    colors = [POS if v >= 0 else NEG for v in vals]
    b.barh(list(y), vals, color=colors, height=0.56)
    for yi, v in zip(y, vals):
        label = signed(v)
        b.text(v + (0.4 if v >= 0 else -0.4), yi, label, va="center",
               ha="left" if v >= 0 else "right", color=INK, fontsize=16, fontweight="bold")
    b.axvline(0, color=INK_2, linewidth=1.2)
    b.set_xlim(-13, 4)
    b.set_yticks(list(y), [""] * len(y))
    b.set_xlabel("CoD minus KD accuracy\n(points, mean of 6 datasets)", fontsize=15)
    style_axis(b)
    fig.savefig(out / "fig_flip_rate_vs_outcome.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def conflict_bins(bins: pd.DataFrame, out: Path):
    df = bins.copy()
    labels = ["0–25%", "25–50%", "50–75%", "75–100%"]
    x = range(len(df))
    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    vals = df["mean_cod_minus_kd"]
    colors = [POS if v >= 0 else NEG for v in vals]
    ax.bar(list(x), vals, color=colors, width=0.56)
    for xi, v, n in zip(x, vals, df["n_runs"]):
        ax.text(xi, v - 0.35 if v < 0 else v + 0.2, signed(v), ha="center",
                va="top" if v < 0 else "bottom", color=INK, fontsize=17, fontweight="bold")
        ax.text(xi, 0.35, f"{n} runs", ha="center", va="bottom", color=INK_2, fontsize=13)
    ax.axhline(0, color=INK_2, linewidth=1.2)
    ax.set_xticks(list(x), labels, fontsize=16)
    ax.set_xlabel("Share of a run's CFEs whose training label\nthe teacher disagrees with", fontsize=15)
    ax.set_ylabel("CoD minus KD (points)", fontsize=14)
    ax.set_ylim(-8.5, 2)
    style_axis(ax, grid_axis="y")
    fig.savefig(out / "fig_conflict_bins.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def boundary_distribution(cfe: pd.DataFrame, out: Path):
    """Teacher probability of the training label, CFEs vs real anchors."""
    cod = cfe[cfe["condition"] == "cod"]
    edges = [0.0, 0.1, 0.5, 0.9, 1.0001]
    names = ["< 0.1", "0.1 - 0.5", "0.5 - 0.9", "> 0.9"]
    legend_names = ["< 0.1  strongly disagrees", "0.1 - 0.5  leans against",
                    "0.5 - 0.9  leans toward", "> 0.9  strongly agrees"]
    colors = RAMP
    rows, row_names = [], []
    for g in GENERATOR_ORDER:
        p = cod.loc[cod["generator"] == g, "p_label"]
        rows.append(pd.cut(p, edges, labels=names, right=False).value_counts(normalize=True).reindex(names))
        row_names.append(GENERATOR_NAMES[g] + " CFEs")
    anchors = cfe.drop_duplicates(["generator", "dataset", "seed", "anchor_id"])["anchor_p_label"]
    rows.append(pd.cut(anchors, edges, labels=names, right=False).value_counts(normalize=True).reindex(names))
    row_names.append("Real sentences")

    fig, ax = plt.subplots(figsize=(11.0, 6.4))
    y = list(range(len(rows)))[::-1]
    for yi, r in zip(y, rows):
        left = 0.0
        for name, color in zip(names, colors):
            w = float(r[name]) * 100
            ax.barh(yi, w, left=left, color=color, height=0.62, edgecolor=SURFACE, linewidth=2)
            if w >= 6:
                ax.text(left + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=14,
                        color="#FFFFFF" if color in RAMP_WHITE_TEXT else INK, fontweight="bold")
            left += w
    ax.set_yticks(y, row_names, fontsize=15)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of sentences", fontsize=14)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, legend_names, ncol=2, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), fontsize=14,
              title="Teacher's probability that the training label is correct",
              title_fontsize=14)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.tick_params(length=0)
    fig.savefig(out / "fig_boundary_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="analysis/output/cfe_quality_seeds0-4", type=Path)
    args = parser.parse_args()
    out = args.input / "figures"
    out.mkdir(parents=True, exist_ok=True)
    by_gen = pd.read_csv(args.input / "by_generator.csv")
    bins = pd.read_csv(args.input / "conflict_bins.csv")
    cfe = pd.read_csv(args.input / "cfe_rows.csv")
    flip_rate_and_outcome(by_gen, out)
    conflict_bins(bins, out)
    boundary_distribution(cfe, out)
    print("Wrote figures to", out)


if __name__ == "__main__":
    main()
