"""Would a globally most diverse CFE set differ from the greedy diverse_8 selection?

For every anchor of every diverse_8 run in seeds 5-9 (local generation caches), this
rebuilds the eligible pool exactly as the experiment did (diverse_cod.select._pool with
require_teacher_flip=false), then compares four ways to pick 3 CFEs:
  greedy      the experiment's selection (diverse_cod.select.select_candidates)
  global_min  the triple with the largest minimum pairwise angle (exhaustive search)
  global_mean the triple with the largest mean pairwise angle (exhaustive search)
  random      expected value over all triples (what random_8 gets on average)
No student is trained; this only measures the selected sets.

Outputs (analysis/output/selection_global_vs_greedy_seeds5-9/):
  per_anchor.csv, by_generator.csv

Usage:
  python analysis/selection_global_vs_greedy.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diverse_cod.select import _pool, select_candidates  # noqa: E402

GENERATORS = ["phi35_mini", "qwen25_15b", "qwen25_3b", "smollm2_17b"]
GENERATOR_NAMES = {"phi35_mini": "Phi-3.5-mini", "qwen25_15b": "Qwen2.5-1.5B",
                   "qwen25_3b": "Qwen2.5-3B", "smollm2_17b": "SmolLM2-1.7B"}
DATASETS = ["amazon", "cola", "imdb", "sst2", "yelp", "sentiment140"]
N_PICK = 3


def triple_stats(angles: np.ndarray, triple) -> tuple[float, float]:
    a, b, c = triple
    pair = np.array([angles[a, b], angles[a, c], angles[b, c]])
    return float(pair.min()), float(pair.mean())


def analyse_anchor(anchor: dict, pool: list[dict], seed: int) -> dict:
    accepted, directions, _ = _pool(anchor, pool, require_teacher_flip=False)
    n = len(accepted)
    angles = np.degrees(np.arccos(np.clip(directions @ directions.T, -1.0, 1.0)))
    chosen, _ = select_candidates(anchor, pool, N_PICK, method="diverse", seed=seed,
                                  require_teacher_flip=False)
    index = {row["id"]: i for i, row in enumerate(accepted)}
    greedy = tuple(index[row["id"]] for row in chosen)
    triples = np.array(list(itertools.combinations(range(n), N_PICK)))
    pa = angles[triples[:, 0], triples[:, 1]]
    pb = angles[triples[:, 0], triples[:, 2]]
    pc = angles[triples[:, 1], triples[:, 2]]
    mins = np.minimum(np.minimum(pa, pb), pc)
    means = (pa + pb + pc) / 3
    best_min = tuple(triples[int(np.argmax(mins))])
    best_mean = tuple(triples[int(np.argmax(means))])
    # A candidate is flipped when it passed validation (rejection_reason is None).
    flipped = np.array([row.get("rejection_reason") is None for row in accepted], dtype=float)
    out = dict(pool_size=n, random_min=float(mins.mean()), random_mean=float(means.mean()),
               random_flipped=float(flipped.mean()))
    for name, triple in (("greedy", greedy), ("global_min", best_min), ("global_mean", best_mean)):
        tmin, tmean = triple_stats(angles, triple)
        out[f"{name}_min"] = tmin
        out[f"{name}_mean"] = tmean
        out[f"{name}_flipped"] = float(flipped[list(triple)].mean())
    out["greedy_is_global_min"] = set(greedy) == set(best_min) or np.isclose(out["greedy_min"], out["global_min_min"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", default="artifacts/generator_suite", type=Path)
    parser.add_argument("--runs", default="analysis/data/generator_suite_seeds5-9", type=Path)
    parser.add_argument("--output", default="analysis/output/selection_global_vs_greedy_seeds5-9", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in GENERATORS:
        for ds in DATASETS:
            for seed in range(5, 10):
                run_path = args.runs / g / ds / "k32" / f"seed{seed}" / "diverse_8" / "run.json"
                if not run_path.exists():
                    continue  # infeasible cell
                training = set(json.loads(run_path.read_text(encoding="utf-8"))["training_ids"])
                art = args.artifacts / g
                anchors = {a["id"]: a for a in json.loads(
                    (art / "scored" / ds / f"seed{seed}.json").read_text(encoding="utf-8"))}
                pools = json.loads((art / "validated" / ds / f"seed{seed}" / "eligible_pools.json")
                                   .read_text(encoding="utf-8"))["pools"]
                for aid, pool in pools.items():
                    if aid not in training:
                        continue
                    rows.append(dict(generator=g, dataset=ds, seed=seed, anchor_id=aid,
                                     **analyse_anchor(anchors[aid], pool, seed)))
    df = pd.DataFrame(rows)
    df.to_csv(args.output / "per_anchor.csv", index=False)
    cols = [c for c in df.columns if c.endswith(("_min", "_mean", "_flipped")) and c != "greedy_is_global_min"]
    cols += ["greedy_is_global_min", "pool_size"]
    by_gen = df.groupby("generator")[cols].mean().loc[GENERATORS]
    by_gen.insert(0, "anchors", df.groupby("generator").size().loc[GENERATORS])
    by_gen.to_csv(args.output / "by_generator.csv")
    pd.set_option("display.width", 250)
    print(by_gen.round(2).T.to_string())


if __name__ == "__main__":
    main()
