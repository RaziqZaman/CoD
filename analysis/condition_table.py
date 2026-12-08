"""Mean student accuracy per generator and condition (KD, CoD, random_8, diverse_8), seeds 0-9.

Accuracy = mean over datasets of the per-dataset mean over seeds. The difference to KD is
the paired value from analysis/cod_vs_kd_10seeds.py (same seeds only), read from its
by_generator.csv outputs, so run that script for cod, random_8 and diverse_8 vs kd first.

Output: analysis/output/condition_table_10seeds.csv

Usage:
  python analysis/condition_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

GENERATORS = ["phi35_mini", "qwen25_15b", "qwen25_3b", "smollm2_17b"]
CONDITIONS = ["kd", "cod", "random_8", "diverse_8"]
SOURCES = [("results/generator_suite", range(0, 5)), ("analysis/data/generator_suite_seeds5-9", range(5, 10))]


def main():
    rows = []
    for root, seeds in SOURCES:
        for path in Path(root).glob("*/*/k32/seed*/*/metrics.json"):
            m = json.loads(path.read_text(encoding="utf-8"))
            if m["seed"] in seeds and m["condition"] in CONDITIONS:
                rows.append(dict(generator=path.parents[4].name, dataset=m["dataset"], seed=m["seed"],
                                 condition=m["condition"], accuracy=100 * m["accuracy"]))
    df = pd.DataFrame(rows)
    acc = (df.groupby(["generator", "condition", "dataset"]).accuracy.mean()
             .groupby(["generator", "condition"]).mean().unstack()[CONDITIONS].loc[GENERATORS])
    runs = df.groupby(["generator", "condition"]).size().unstack()[CONDITIONS].loc[GENERATORS]
    out = acc.round(1).add_suffix("_acc")
    for c in CONDITIONS[1:]:
        diff = pd.read_csv(f"analysis/output/{c}_vs_kd_10seeds/by_generator.csv").set_index("generator")
        out[f"{c}_minus_kd"] = diff.loc[GENERATORS, "mean_diff"].round(1)
        out[f"{c}_ci"] = [f"[{lo:.1f}, {hi:.1f}]" for lo, hi in
                          zip(diff.loc[GENERATORS, "ci_low"], diff.loc[GENERATORS, "ci_high"])]
    out = out.join(runs.add_suffix("_runs"))
    out.to_csv("analysis/output/condition_table_10seeds.csv")
    pd.set_option("display.width", 250)
    print(out.to_string())


if __name__ == "__main__":
    main()
