"""How many different rewrites does each generator produce per anchor?

For every anchor that received CFE candidates (seeds 0-4 from the teammate's
evidence, seeds 5-9 from our local artifacts) this counts:
  distinct_r0   distinct texts among the first-round attempts (16 per anchor; the
                second round only runs when the first one is not enough, so round 0
                is the fair comparison across generators)
  eligible      candidates usable for selection when teacher flips are not required:
                rejection_reason is None, teacher_nonflip or wrong_target_class
                (exact-duplicate texts are already rejected upstream). Selection may
                drop a few more near-identical directions; that step needs teacher
                representations, which the exported evidence does not keep.
It also reads the selection diversity that the runs logged (mean pairwise angle
between the chosen CFE directions, random_8 vs diverse_8).

Outputs: analysis/output/cfe_diversity_seeds0-9/
  per_anchor.csv, by_generator.csv, by_generator_dataset.csv, rejection_reasons.csv,
  selection_angle.csv, fig_cfe_diversity.png

Usage:
  python analysis/cfe_diversity.py
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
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
ELIGIBLE = {None, "teacher_nonflip", "wrong_target_class"}
BLUE, LIGHT, INK, INK_2 = "#257DE0", "#9DC8F7", "#000000", "#444444"


def norm(text: str) -> str:
    return " ".join(str(text).casefold().split())


def candidates(base: Path, generator: str, dataset: str, seed: int):
    """All attempts for one generator/dataset/seed, from evidence (0-4) or artifacts (5-9)."""
    if seed < 5:
        path = base / "evidence/generator_suite" / generator / "validated" / dataset / f"seed{seed}" / "candidate_diagnostics.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["candidates"]
        return None
    path = base / "artifacts/generator_suite" / generator / "validated" / dataset / f"seed{seed}" / "eligible_pools.json"
    if not path.exists():
        return None
    pools = json.loads(path.read_text(encoding="utf-8"))["pools"]
    return [row for rows in pools.values() for row in rows]


def per_anchor_table(base: Path):
    rows, reasons = [], Counter()
    reasons_by_gen = defaultdict(Counter)
    for g in GENERATORS:
        for ds in DATASETS:
            for seed in range(10):
                cands = candidates(base, g, ds, seed)
                if cands is None:
                    continue
                by_anchor = defaultdict(list)
                for c in cands:
                    by_anchor[c["anchor_id"]].append(c)
                    reasons_by_gen[g][c.get("rejection_reason") or "accepted"] += 1
                for aid, cs in by_anchor.items():
                    r0 = [c for c in cs if c.get("generation_metadata", {}).get("round", 0) == 0]
                    texts_r0 = [norm(c["text"]) for c in r0 if str(c.get("text", "")).strip()]
                    rows.append(dict(generator=g, dataset=ds, seed=seed, anchor_id=aid,
                                     attempts=len(cs), attempts_r0=len(r0),
                                     distinct_r0=len(set(texts_r0)),
                                     top_text_share_r0=(Counter(texts_r0).most_common(1)[0][1] / len(texts_r0)) if texts_r0 else np.nan,
                                     eligible=sum(c.get("rejection_reason") in ELIGIBLE for c in cs)))
    reason_table = pd.DataFrame(reasons_by_gen).fillna(0).astype(int)
    reason_table = (reason_table / reason_table.sum()).T
    return pd.DataFrame(rows), reason_table


def selection_angles(base: Path):
    rows = []
    for root in ("results/generator_suite", "analysis/data/generator_suite_seeds5-9"):
        for path in sorted((base / root).glob("*/*/k32/seed*/*/metrics.json")):
            condition = path.parent.name
            if condition not in ("random_8", "diverse_8"):
                continue
            m = json.loads(path.read_text(encoding="utf-8"))
            angle = m.get("selection", {}).get("mean_pairwise_angle")
            if angle is not None:
                rows.append(dict(generator=path.parents[4].name, dataset=m["dataset"], seed=m["seed"],
                                 condition=condition, angle_deg=float(np.degrees(angle))))
    df = pd.DataFrame(rows)
    return df.pivot_table(index="generator", columns="condition", values="angle_deg", aggfunc="mean")


def summarize(per_anchor: pd.DataFrame, by):
    return per_anchor.groupby(by).agg(
        anchors=("anchor_id", "size"),
        mean_distinct_r0=("distinct_r0", "mean"),
        mean_attempts_r0=("attempts_r0", "mean"),
        mean_top_text_share_r0=("top_text_share_r0", "mean"),
        share_one_distinct_r0=("distinct_r0", lambda s: (s <= 1).mean()),
        median_eligible=("eligible", "median"),
        share_eligible_ge3=("eligible", lambda s: (s >= 3).mean()),
        share_eligible_0=("eligible", lambda s: (s == 0).mean()),
    ).reset_index()


def figure(by_gen: pd.DataFrame, angles: pd.DataFrame, out: Path):
    """Left: distinct texts per sentence. Right: how different the chosen CFEs' directions are."""
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "axes.edgecolor": "#999999",
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    df = by_gen.set_index("generator").loc[GENERATORS]
    ang = angles.loc[GENERATORS]
    names = [GENERATOR_NAMES[g] for g in GENERATORS]
    y = np.arange(len(df))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.0, 6.2), gridspec_kw={"wspace": 0.08})
    a.barh(y, df["mean_distinct_r0"], color=BLUE, height=0.56)
    for yi, v, n in zip(y, df["mean_distinct_r0"], df["mean_attempts_r0"]):
        a.text(v + 0.3, yi, f"{v:.1f} of {n:.0f}", va="center", fontsize=16, fontweight="bold", color=INK)
    a.set_xlim(0, 21)
    a.set_yticks(y, names, fontsize=16)
    a.set_xlabel("Different rewrite texts per sentence\n(first 16 attempts)", fontsize=15, color=INK_2)
    h = 0.36
    for offset, cond, color, label in ((h / 2, "random_8", LIGHT, "random_8 (chosen at random)"),
                                        (-h / 2, "diverse_8", BLUE, "diverse_8 (chosen to differ)")):
        vals = ang[cond].to_numpy()
        b.barh(y + offset, vals, color=color, height=h, label=label)
        for yi, v in zip(y + offset, vals):
            b.text(v + 1.0, yi, f"{v:.0f}\u00b0", va="center", fontsize=14, fontweight="bold", color=INK)
    b.set_xlim(0, 100)
    b.set_yticks(y, [""] * len(y))
    b.set_xlabel("Angle between the chosen CFEs' change directions\n(0\u00b0 = same change, 90\u00b0 = unrelated)",
                 fontsize=15, color=INK_2)
    b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=13)
    for ax in (a, b):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#E5E5E5")
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.savefig(out / "fig_cfe_diversity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=".", type=Path)
    parser.add_argument("--output", default="analysis/output/cfe_diversity_seeds0-9", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    per_anchor, reasons = per_anchor_table(args.base)
    by_gen = summarize(per_anchor, ["generator"])
    by_gen_ds = summarize(per_anchor, ["generator", "dataset"])
    angles = selection_angles(args.base)
    per_anchor.to_csv(args.output / "per_anchor.csv", index=False)
    by_gen.to_csv(args.output / "by_generator.csv", index=False)
    by_gen_ds.to_csv(args.output / "by_generator_dataset.csv", index=False)
    reasons.to_csv(args.output / "rejection_reasons.csv")
    angles.to_csv(args.output / "selection_angle.csv")
    figure(by_gen, angles, args.output)
    pd.set_option("display.width", 220)
    print(by_gen.round(3).to_string(index=False))
    print(by_gen_ds.pivot(index="dataset", columns="generator", values="mean_distinct_r0").round(1))
    print(reasons.round(3).to_string())
    print(angles.round(1))


if __name__ == "__main__":
    main()
