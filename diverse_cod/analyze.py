"""Analyze real completed runs without filling missing seeds or inventing results.

Run: python -m diverse_cod.analyze --root results/sst2 --output reports/sst2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable

PRIMARY_SEEDS = (0, 1, 2, 3, 4)
METRICS = ("accuracy", "macro_f1", "agreement", "train_seconds", "eval_seconds", "peak_vram_gb")
COLORS = {"KD": "#333333", "CoD": "#009E73", "Random": "#0072B2", "Diverse": "#D55E00", "Real only": "#777777"}


def summarize(values: Iterable[float]) -> dict:
    """Across-seed descriptives; t CI only with at least five independent runs."""
    values = [float(x) for x in values]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected finite, nonempty observations")
    n = len(values)
    avg = mean(values)
    sd = stdev(values) if n > 1 else None
    lo = hi = None
    if n >= 5:
        from scipy.stats import t
        half = float(t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
        lo, hi = avg - half, avg + half
    return {"n": n, "mean": avg, "sd": sd, "ci95_low": lo, "ci95_high": hi}


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _selection_value(record: dict, names: tuple[str, ...]):
    selection = record.get("selection") or {}
    for name in names:
        value = selection.get(name, record.get(name))
        if _number(value):
            return float(value)
    return None


def load_completed(root: Path) -> list[dict]:
    records, seen = [], set()
    for path in sorted(root.rglob("metrics.json")):
        record = json.loads(path.read_text())
        if record.get("status", "completed") != "completed":
            continue
        required = ("dataset", "budget", "seed", "condition", "real_count", "total_count", "accuracy", "macro_f1", "agreement")
        if any(key not in record for key in required):
            raise ValueError(f"Incomplete metric schema: {path}")
        for metric in ("accuracy", "macro_f1", "agreement"):
            if not _number(record[metric]) or not 0 <= record[metric] <= 1:
                raise ValueError(f"Invalid {metric}: {path}")
        key = tuple(record[name] for name in ("dataset", "budget", "seed", "condition"))
        if key in seen:
            raise ValueError(f"Duplicate experiment {key}; analyze smoke/primary roots separately")
        seen.add(key)
        record["metrics_path"] = str(path)
        records.append(record)
    return records


def _expected_seeds(values):
    values = tuple(values)
    if (not values or any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in values)
            or len(values) != len(set(values))):
        raise ValueError("Expected seeds must be distinct nonnegative integers")
    return tuple(sorted(values))


def paired_comparisons(records: list[dict], expected_seeds=PRIMARY_SEEDS) -> list[dict]:
    """Pair by dataset, budget and seed; never treat examples as seed replicates."""
    expected_seeds = _expected_seeds(expected_seeds)
    lookup = {(r["dataset"], r["budget"], r["seed"], r["condition"]): r for r in records}
    groups = sorted({(r["dataset"], r["budget"], r["condition"]) for r in records})
    output = []
    for dataset, budget, condition in groups:
        comparators = ["cod"] if condition != "cod" else []
        if condition.startswith("diverse_"):
            comparators.append(condition.replace("diverse_", "random_", 1))
        for reference in comparators:
            seeds, differences = [], []
            for seed in sorted({r["seed"] for r in records}):
                a = lookup.get((dataset, budget, seed, condition))
                b = lookup.get((dataset, budget, seed, reference))
                if a and b:
                    seeds.append(seed)
                    differences.append(a["accuracy"] - b["accuracy"])
            if not differences:
                continue
            stats = summarize(differences)
            output.append({"dataset": dataset, "budget": budget, "condition": condition,
                           "reference": reference, "paired_seeds": json.dumps(seeds),
                           **stats, "complete_primary_pairing": seeds == list(expected_seeds)})
    return output


def _series_name(condition: str) -> str:
    if condition == "kd": return "KD"
    if condition == "cod": return "CoD"
    if condition.startswith("random_"): return "Random"
    if condition.startswith("diverse_"): return "Diverse"
    return "Real only"


def _figures(records: list[dict], summaries: list[dict], paired: list[dict], output: Path) -> list[str]:
    if not records:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 220, "pdf.fonttype": 42})
    paths = []
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    groups = sorted({(r["dataset"], r["budget"]) for r in records})
    for dataset, budget in groups:
        subset = [s for s in summaries if s["dataset"] == dataset and s["budget"] == budget]
        fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
        for series in COLORS:
            rows = sorted([s for s in subset if _series_name(s["condition"]) == series], key=lambda s: s["real_count"])
            if not rows: continue
            x = [s["real_count"] for s in rows]
            y = [s["accuracy_mean"] * 100 for s in rows]
            ax.plot(x, y, marker="o", label=series, color=COLORS[series], linestyle="--" if series == "Real only" else "-")
            for row, xx, yy in zip(rows, x, y):
                if row.get("accuracy_ci95_low") is not None:
                    low, high = row["accuracy_ci95_low"] * 100, row["accuracy_ci95_high"] * 100
                    ax.errorbar([xx], [yy], yerr=[[yy-low], [high-yy]], fmt="none", capsize=3, color=COLORS[series])
                ax.annotate(f"n={row['n']}", (xx, yy), xytext=(3, 6), textcoords="offset points", fontsize=7)
        ax.set(xlabel="Real labeled training anchors", ylabel="Held-out accuracy (%)", title=f"{dataset.upper()} · total budget k={budget}")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.15)
        ax.set_xticks(sorted({s["real_count"] for s in subset}))
        stem = f"{dataset}_k{budget}_accuracy_vs_anchors"
        for ext in ("png", "pdf"):
            path = figures / f"{stem}.{ext}"; fig.savefig(path); paths.append(str(path))
        plt.close(fig)

        pairs = [p for p in paired if p["dataset"] == dataset and p["budget"] == budget and p["reference"].startswith("random_")]
        if pairs:
            fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
            for i, row in enumerate(pairs):
                avg = row["mean"] * 100
                ax.scatter([i], [avg], color=COLORS["Diverse"], s=45, zorder=3)
                if row["ci95_low"] is not None:
                    ax.errorbar([i], [avg], yerr=[[avg-row["ci95_low"]*100], [row["ci95_high"]*100-avg]], fmt="none", color=COLORS["Diverse"], capsize=4)
            ax.axhline(0, color="#555555", lw=1)
            ax.set_xticks(range(len(pairs)), [f"{p['condition'].split('_')[-1]} anchors\nn={p['n']} paired seeds" for p in pairs])
            ax.set(ylabel="Diverse − random accuracy (percentage points)", title=f"{dataset.upper()} · fixed budget k={budget}")
            stem = f"{dataset}_k{budget}_random_vs_diverse"
            for ext in ("png", "pdf"):
                path = figures / f"{stem}.{ext}"; fig.savefig(path); paths.append(str(path))
            plt.close(fig)

        lookup = {(r["seed"], r["condition"]): r for r in records if r["dataset"] == dataset and r["budget"] == budget}
        scatter = []
        for (seed, condition), diverse in lookup.items():
            if not condition.startswith("diverse_"): continue
            random = lookup.get((seed, condition.replace("diverse_", "random_", 1)))
            if random is None: continue
            names = ("mean_pairwise_angle", "mean_pairwise_angle_radians", "mean_angle", "direction_diversity")
            d, r = _selection_value(diverse, names), _selection_value(random, names)
            if d is not None and r is not None:
                scatter.append({"dataset": dataset, "budget": budget, "seed": seed, "condition": condition,
                                "diversity_difference": d-r, "accuracy_difference": diverse["accuracy"]-random["accuracy"]})
        _write_csv(output / f"{dataset}_k{budget}_diversity_gain.csv", scatter)
        if scatter:
            fig, ax = plt.subplots(figsize=(5.5, 3.8), constrained_layout=True)
            for row in scatter:
                ax.scatter(row["diversity_difference"], row["accuracy_difference"]*100, color=COLORS["Diverse"])
                ax.annotate(f"s{row['seed']}/{row['condition'].split('_')[-1]}", (row["diversity_difference"], row["accuracy_difference"]*100), xytext=(3,3), textcoords="offset points", fontsize=7)
            ax.axhline(0, color="#777777", lw=.8); ax.axvline(0, color="#777777", lw=.8)
            ax.set(xlabel="Diverse − random mean pairwise angle (radians)", ylabel="Accuracy difference (percentage points)", title=f"{dataset.upper()} · descriptive paired observations")
            stem = f"{dataset}_k{budget}_diversity_vs_gain"
            for ext in ("png", "pdf"):
                path = figures / f"{stem}.{ext}"; fig.savefig(path); paths.append(str(path))
            plt.close(fig)
    return paths


def analyze_results(root, output_dir, expected_seeds=PRIMARY_SEEDS):
    expected_seeds = _expected_seeds(expected_seeds)
    root, output = Path(root), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = load_completed(root)
    flat_rows = []
    for record in records:
        row = {k: v for k, v in record.items() if not isinstance(v, (dict, list))}
        for key, value in (record.get("selection") or {}).items():
            if _number(value): row[f"selection_{key}"] = value
        flat_rows.append(row)
    _write_csv(output / "runs.csv", flat_rows)
    summaries = []
    for dataset, budget, condition in sorted({(r["dataset"],r["budget"],r["condition"]) for r in records}):
        rs = [r for r in records if (r["dataset"],r["budget"],r["condition"]) == (dataset,budget,condition)]
        counts = {(r["real_count"],r["total_count"]) for r in rs}
        if len(counts) != 1: raise ValueError(f"Inconsistent budgets in {dataset}/{budget}/{condition}")
        real, total = counts.pop()
        row = {"dataset": dataset, "budget": budget, "condition": condition, "real_count": real,
               "total_count": total, "n": len(rs), "seeds": json.dumps(sorted(r["seed"] for r in rs)),
               "missing_primary_seeds": json.dumps(sorted(set(expected_seeds)-{r["seed"] for r in rs}))}
        for metric in METRICS:
            values = [r[metric] for r in rs if _number(r.get(metric))]
            if values:
                row.update({f"{metric}_{key}": value for key,value in summarize(values).items() if key != "n"})
        for key in sorted({k for r in rs for k,v in (r.get("selection") or {}).items() if _number(v)}):
            values = [r["selection"][key] for r in rs if _number((r.get("selection") or {}).get(key))]
            row[f"selection_{key}_mean"] = mean(values)
        summaries.append(row)
    paired = paired_comparisons(records, expected_seeds)
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "paired_comparisons.csv", paired)
    status_sources = {str(path): json.loads(path.read_text()) for path in sorted(root.rglob("status.json"))}
    (output / "execution_status_sources.json").write_text(json.dumps(status_sources, indent=2)+"\n")
    figures = _figures(records, summaries, paired, output)
    lines = ["# Diverse-CoD: observed results", "", f"Source: `{root}`. Completed metric files: **{len(records)}**.", "",
             "Only executed, completed runs appear below. Missing seeds are not imputed. Paper numbers are excluded from these tables.", ""]
    if not records:
        lines += ["No completed model experiments were found. No experimental figures or numerical claims were generated."]
    else:
        lines += ["| Dataset | k | Condition | Real / total | Seeds completed | Accuracy mean ± SD (%) | Macro-F1 | Agreement |", "|---|---:|---|---:|---:|---:|---:|---:|"]
        for s in summaries:
            sd = f" ± {s['accuracy_sd']*100:.2f}" if s["accuracy_sd"] is not None else " (SD unavailable)"
            lines += [f"| {s['dataset']} | {s['budget']} | {s['condition']} | {s['real_count']} / {s['total_count']} | {s['n']} | {s['accuracy_mean']*100:.2f}{sd} | {s['macro_f1_mean']:.4f} | {s['agreement_mean']:.4f} |"]
        lines += ["", "## Paired comparisons", "", "Positive differences favor the condition. Intervals are exploratory 95% Student-t intervals over seeds, shown only with at least five paired runs; they describe training/anchor variability conditional on the fixed evaluation set and generator pools. They do not include all dataset or model uncertainty. Multiple comparisons are not confirmatory tests.", "", "| Dataset | k | Condition − reference | Paired n | Accuracy difference (pp) | 95% interval (pp) |", "|---|---:|---|---:|---:|---:|"]
        for p in paired:
            interval = f"[{100*p['ci95_low']:.2f}, {100*p['ci95_high']:.2f}]" if p["ci95_low"] is not None else "Unavailable: fewer than five pairs"
            lines += [f"| {p['dataset']} | {p['budget']} | {p['condition']} − {p['reference']} | {p['n']} | {100*p['mean']:.2f} | {interval} |"]
        lines += ["", "## Label efficiency", "", "The predeclared descriptive target is the observed standard-CoD mean accuracy at the same total budget. The quantity below is the smallest **observed** real-anchor budget whose mean reaches that target. It is not an equivalence test, and sparse points do not justify interpolation or a precise equivalent-budget estimate."]
        for dataset,budget in sorted({(s["dataset"],s["budget"]) for s in summaries}):
            group = [s for s in summaries if (s["dataset"],s["budget"]) == (dataset,budget)]
            base = next((s for s in group if s["condition"] == "cod"), None)
            if base:
                target = base["accuracy_mean"]
                eligible = [s for s in group if s["accuracy_mean"] >= target and s["n"] == base["n"] and s["seeds"] == base["seeds"]]
                minimum = min(s["real_count"] for s in eligible)
                achievers = ", ".join(s["condition"] for s in eligible if s["real_count"] == minimum)
                lines += [f"- {dataset}, k={budget}: target {target*100:.2f}%; smallest observed budget {minimum} real anchors ({achievers}); {base['n']} matched seeds."]
            else:
                lines += [f"- {dataset}, k={budget}: standard CoD incomplete; target comparison unavailable."]
        lines += ["", "## Figures and interpretation", "", "Accuracy curves show observed means; connecting lines guide the eye and do not establish interpolation. Error bars, where present, are 95% seed-level t intervals. Real-only controls have different total training budgets. Diversity-versus-gain scatter points are paired by seed and anchor count; repeated points sharing a seed are dependent, so no naive pooled significance test or causal correlation is reported. Check `runs.csv` and `summary.csv` for available edit-distance, confidence, candidate-pool, validity, runtime and VRAM measurements."]
        for path in figures:
            if path.endswith(".png"):
                lines += ["", f"![{Path(path).stem}](figures/{Path(path).name})"]
    expected_text = ", ".join(str(seed) for seed in expected_seeds)
    lines += ["", "## Missing runs and limitations", "", f"Expected primary seeds: {expected_text}. `summary.csv` lists missing seeds per observed condition. `execution_status_sources.json` preserves runner status records, including failures/infeasibility and conditions with no completed metric file. A one-seed smoke run establishes execution only. Neither lack of statistical significance nor similar point estimates establishes equivalence. Angular representation diversity is a proxy, not a proof of boundary coverage. Automatic teacher flips do not certify human semantic validity.", ""]
    (output / "results.md").write_text("\n".join(lines))
    manifest = {"source": str(root), "completed_runs": len(records), "figures": figures,
                "summaries": len(summaries), "paired_comparisons": len(paired)}
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=PRIMARY_SEEDS,
                        help="Expected seed IDs for missing/completeness fields (default: 0 1 2 3 4)")
    args = parser.parse_args()
    print(json.dumps(analyze_results(args.root, args.output, args.expected_seeds), indent=2))


if __name__ == "__main__":
    main()
