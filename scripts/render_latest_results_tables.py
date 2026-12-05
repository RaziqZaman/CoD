#!/usr/bin/env python3
"""Render audited five-seed accuracy tables without running new experiments."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "results/paper_single_20261204"
GLOBAL = ROOT / "results/global_selection_20261204"
ARCHIVE = ROOT / "results/generator_suite"
GENERATORS = {
    "qwen25_15b": "Qwen2.5 · 1.5B",
    "smollm2_17b": "SmolLM2 · 1.7B",
    "qwen25_3b": "Qwen2.5 · 3B",
    "phi35_mini": "Phi-3.5 Mini",
}
DATASETS = {
    "amazon": "Amazon", "cola": "CoLA", "imdb": "IMDb",
    "sst2": "SST-2", "yelp": "Yelp", "sentiment140": "Sentiment140",
}
METHODS = {
    "no_flip": ["kd", "single", "cod", "paper_global_diverse",
                "strategy_global_diverse", "paper_global_boundary",
                "strategy_global_boundary"],
    "flip_required": ["kd", "single_flip", "custom_cod_strict_not_run",
                      "paper_strict_global_diverse", "strategy_strict_global_diverse",
                      "paper_strict_global_boundary", "strategy_strict_global_boundary"],
}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def collect():
    """Load actual run metrics and cross-check the existing combined summary."""
    runs = {}
    sources = set()

    def add(generator, dataset, method, seed, path, expected=None):
        metrics = json.loads(path.read_text())
        accuracy = float(metrics["accuracy"]) * 100
        assert 0 <= accuracy <= 100, path
        if expected is not None:
            assert math.isclose(accuracy, float(expected) * 100, abs_tol=1e-9), path
        key = (generator, dataset, method)
        assert seed not in runs.setdefault(key, {}), (key, seed)
        runs[key][seed] = accuracy
        sources.add(path)

    for generator in GENERATORS:
        for dataset in DATASETS:
            for method in ("kd", "cod"):
                for seed in range(5):
                    add(generator, dataset, method, seed,
                        ARCHIVE / generator / dataset / "k32" / f"seed{seed}" / method / "metrics.json")

    for row in read_csv(SINGLE / "analysis/run_metrics.csv"):
        if row["status"] != "completed":
            continue
        method = "single" if row["policy"] == "unchecked" else "single_flip"
        path = (SINGLE / row["generator"] / row["policy"] / row["dataset"] / "k32"
                / f"seed{row['seed']}" / "cod_single/metrics.json")
        add(row["generator"], row["dataset"], method, int(row["seed"]), path, row["accuracy"])

    for row in read_csv(GLOBAL / "analysis/run_metrics.csv"):
        if row["status"] != "completed":
            continue
        policy = "_strict" if row["policy"] == "strict" else ""
        method = f"{row['prompt']}{policy}_{row['condition']}"
        add(row["generator"], row["dataset"], method, int(row["seed"]),
            ROOT / row["metrics_path"], row["accuracy"])

    summary_path = SINGLE / "analysis/full_table_metrics.csv"
    summaries = {(r["generator"], r["dataset"], r["method"]): r for r in read_csv(summary_path)}
    sources.update([summary_path, SINGLE / "analysis/run_metrics.csv", GLOBAL / "analysis/run_metrics.csv"])
    # The KD copies are reused controls, not independent generator-specific fits.
    for dataset in DATASETS:
        reference = runs[("qwen25_15b", dataset, "kd")]
        assert all(runs[(g, dataset, "kd")] == reference for g in GENERATORS)

    cells = []
    for table, methods in METHODS.items():
        for generator in GENERATORS:
            for dataset in DATASETS:
                kd = runs[(generator, dataset, "kd")]
                for method in methods:
                    key = (generator, dataset, method)
                    observed = runs.get(key, {})
                    summary = summaries.get(key)
                    if summary is not None:
                        assert sorted(observed) == json.loads(summary["completed_seeds"]), key
                        assert len(observed) == int(summary["n"]), key
                        if observed:
                            assert math.isclose(mean(observed.values()), float(summary["accuracy_mean_percent"]), abs_tol=1e-9), key
                    else:
                        assert not observed, key
                    cells.append({
                        "table": table, "generator": generator, "dataset": dataset,
                        "method": method, "status": ("completed" if observed else "infeasible") if summary else "not_run",
                        "n": len(observed), "planned_seeds": 5 if summary else 0,
                        "completed_seeds": json.dumps(sorted(observed)),
                        "accuracy_percent": mean(observed.values()) if observed else None,
                        "matched_kd_accuracy_percent": mean(kd[s] for s in observed) if observed else None,
                        "paired_delta_vs_kd_pp": mean(observed[s] - kd[s] for s in observed) if observed else None,
                        "displayed_kd_all_seeds_percent": mean(kd.values()),
                    })
    return cells, sources


def render(table, cells, output):
    # Explicit coordinates keep both exported images aligned and fully editable.
    width, height = 18.6, 17.3
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    navy, muted = "#172D42", "#596A79"
    positive, negative = "#14705F", "#B04B43"
    left, right = 0.55, width - 0.55
    xs = [left, left + 1.85, left + 3.25]
    for _ in range(6):
        xs.append(xs[-1] + (right - xs[2]) / 6)
    centers = [(xs[i] + xs[i + 1]) / 2 for i in range(8)]

    def text(x, y, value, size=12, color=navy, **kwargs):
        return ax.text(x, y, value, fontsize=size, color=color, va="center", **kwargs)

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))

    title = "No flip required" if table == "no_flip" else "Teacher flip required"
    text(left, 0.40, "COUNTERFACTUAL DISTILLATION  /  OBSERVED RESULTS", size=10.5, weight="bold", color=muted)
    text(left, 0.92, title, size=29, weight="bold")
    text(left, 1.39, "Accuracy %  (Δ vs KD, percentage points)   ·   Five planned seeds per configuration", size=13, color=muted)
    text(right, 0.40, "04 DEC 2026", size=10.5, color=muted, ha="right")

    header_y, header_h = 1.80, 0.86
    rect(left, header_y, right - left, header_h, navy)
    text(centers[0], 2.23, "Dataset", size=12, color="white", weight="bold", ha="center")
    text(centers[1], 2.12, "KD", size=13, color="white", weight="bold", ha="center")
    text(centers[1], 2.43, "accuracy", size=10, color="#D5DFE8", ha="center")
    for a, b, name in [(2, 3, "CoD"), (4, 5, "Global diversity"), (6, 7, "Global boundary")]:
        text((xs[a] + xs[b + 1]) / 2, 2.06, name, size=13, color="white", weight="bold", ha="center")
        for col, label in [(a, "Paper prompt"), (b, "Custom prompt")]:
            text(centers[col], 2.43, label, size=11, color="#D5DFE8", ha="center")

    lookup = {(c["generator"], c["dataset"], c["method"]): c for c in cells if c["table"] == table}
    y = header_y + header_h
    band_h, row_h = 0.39, 0.42
    for group_index, (generator, generator_label) in enumerate(GENERATORS.items()):
        rect(left, y, right - left, band_h, "#E6EDF3")
        text(left + 0.16, y + band_h / 2, generator_label, size=12, weight="bold")
        if table == "flip_required" and generator != "phi35_mini":
            text(right - 0.16, y + band_h / 2,
                 "Paper CoD: 0/5 completed on every dataset · Global selectors: not run", size=9.5, color=muted, ha="right")
        y += band_h
        for row_index, (dataset, dataset_label) in enumerate(DATASETS.items()):
            rect(left, y, right - left, row_h, "#F7F9FB" if row_index % 2 == 0 else "white")
            text(left + 0.16, y + row_h / 2, dataset_label, size=11.5)
            for col, method in enumerate(METHODS[table], start=1):
                cell = lookup[(generator, dataset, method)]
                center = centers[col]
                if cell["status"] == "not_run":
                    text(center, y + row_h / 2, "Not run", size=10.5, color="#7D8994", ha="center")
                elif cell["n"] == 0:
                    text(center, y + row_h / 2, "Infeasible · 0/5", size=10.5, color="#7D8994", ha="center")
                elif method == "kd":
                    text(center, y + row_h / 2, f"{cell['accuracy_percent']:.2f}", size=12, weight="bold", ha="center")
                else:
                    partial = cell["n"] < 5
                    value_y = y + (0.155 if partial else row_h / 2)
                    text(center - 0.03, value_y, f"{cell['accuracy_percent']:.2f}", size=11.5, ha="right")
                    delta = cell["paired_delta_vs_kd_pp"]
                    text(center + 0.03, value_y, f"({delta:+.2f})", size=10.5,
                         color=positive if delta > 0 else negative if delta < 0 else muted, ha="left")
                    if partial:
                        text(center, y + 0.327, f"n={cell['n']}/5", size=8, color=muted, ha="center")
            ax.plot([left, right], [y + row_h, y + row_h], color="#E8EDF1", lw=0.5)
            y += row_h
        if group_index < len(GENERATORS) - 1:
            y += 0.11

    # Group separators are deliberately subtle; positive/negative colors are descriptive only.
    for x in [xs[1], xs[2], xs[4], xs[6]]:
        ax.plot([x, x], [header_y, y], color="white", lw=0.5, alpha=0.65)

    notes = [
        "READING THE TABLE   Unmarked values use all 5 seeds. n marks completed seeds; infeasible means no training run met the fixed budget.",
        "Δ uses the same completed seeds for the method and KD. For partial results, Δ may differ from subtracting the displayed five-seed KD mean.",
        "BUDGET   KD: 32 originals. CoD: 16 originals + 16 counterfactuals. Global diversity / boundary: 8 originals + 24 counterfactuals.",
        "PROTOCOL   Paper CoD: one greedy output per original, ground-truth source label. Custom CoD: random choice from a filtered pool, teacher source label.",
        "Global methods use repeated sampling, teacher source labels and filtered pools. Paper/custom CoD is not a prompt-only comparison.",
    ]
    if table == "flip_required":
        notes += [
            "COVERAGE   Strict global selection was run only with Phi; strict custom CoD was not run. KD is the shared reference and has no flip requirement.",
            "FLIP RULE   Every selected counterfactual must change the teacher prediction; strict global selection additionally requires target-class agreement.",
        ]
    else:
        notes += [
            "POLICY   No flip required means teacher non-flips are allowed; it does not mean all counterfactuals are non-flips. KD is shared across generators.",
        ]
    notes += ["Green/red indicate positive/negative point differences only, not statistical significance. Source: saved five-seed runs; no projected results included."]
    footer_y = y + 0.34
    ax.plot([left, right], [footer_y - 0.15, footer_y - 0.15], color="#B5C2CC", lw=0.8)
    for line in notes:
        text(left, footer_y, line, size=9.4, color=muted)
        footer_y += 0.24
    assert footer_y < height - 0.1, (footer_y, height)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{table}_results.{extension}", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SINGLE / "analysis/tables")
    args = parser.parse_args()
    cells, sources = collect()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "table_values.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    for table in METHODS:
        render(table, cells, args.output)
    provenance = {
        "description": "Observed results only; 5 planned seeds; matched-seed differences in percentage points.",
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "validation": "Per-run accuracies verified against run_metrics and combined full_table_metrics; KD copies identical across generators.",
        "cells": len(cells),
        "partial_cells": sum(0 < c["n"] < 5 for c in cells),
        "not_run_cells": sum(c["status"] == "not_run" for c in cells),
        "infeasible_cells": sum(c["status"] == "infeasible" for c in cells),
    }
    (args.output / "table_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({k: v for k, v in provenance.items() if k != "source_sha256"}, indent=2))
    print(f"Saved both tables to {args.output}")


if __name__ == "__main__":
    main()
