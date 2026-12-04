"""Analyze the planned global-selection grid without imputing missing runs.

python -m diverse_cod.analyze_global_study --root results/global_selection_20261204

Accuracy and macro-F1 use fractions in the CSVs. Paired rows describe differences
in those fractions, and additionally expose explicitly named percentage-point
columns. All intervals and contrasts are exploratory.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


DIMENSIONS = ("generator", "dataset", "seed", "prompt", "policy", "condition")
GROUPS = ("generator", "dataset", "prompt", "policy", "condition")
OUTCOMES = ("accuracy", "macro_f1")
DEFAULT_ROOT = "results/global_selection_20261204"


def _read(path):
    return json.loads(Path(path).read_text())


def _key(row):
    return tuple(row[name] for name in DIMENSIONS)


def planned_cells(study):
    """Mirror the explicit study design without importing the GPU runner."""
    seeds = study["seeds"]
    if (not seeds or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Study seeds must be distinct nonnegative integers")
    rows = []
    for generator in study["generator_configs"]:
        policies = ["nominal", "strict"] if generator in study["strict_generators"] else ["nominal"]
        for dataset in study["datasets"]:
            for seed in sorted(seeds):
                for prompt in study["prompts"]:
                    for policy in policies:
                        for condition in study["methods"]:
                            rows.append(dict(generator=generator, dataset=dataset, seed=seed,
                                             prompt=prompt, policy=policy, condition=condition))
    if len({_key(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate cells in the planned study")
    return rows


def _metric_path(root, row, budget):
    return (root / row["generator"] / row["prompt"] / row["policy"] / row["dataset"]
            / f"k{budget}" / f"seed{row['seed']}" / row["condition"] / "metrics.json")


def _valid_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _stats(values):
    values = list(values)
    n = len(values)
    avg = mean(values) if n else None
    sd = stdev(values) if n > 1 else None
    low = high = None
    if n >= 5:
        half = float(t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
        low, high = avg - half, avg + half
    return dict(mean=avg, sd=sd, ci95_low=low, ci95_high=high)


def _artifact_root(root, study):
    path = Path(study["artifacts_dir"])
    if path.is_absolute() or path.exists():
        return path
    # Normal repository layout is <repo>/results/<study> and
    # <repo>/artifacts/<study>. This also supports running analysis elsewhere.
    candidate = root.resolve().parent.parent / path
    return candidate if candidate.exists() else path


def _attempts(record, root, study, cache):
    attempts = record.get("attempts_per_anchor")
    if attempts is None:
        group = (record["generator"], record["dataset"], record["seed"])
        if group not in cache:
            path = (_artifact_root(root, study) / group[0] / "paired_pools" / group[1]
                    / f"seed{group[2]}" / "final.json")
            cache[group] = _read(path) if path.exists() else None
        frozen = cache[group]
        if frozen is None:
            return None
        if frozen.get("pools_sha256") != record["pool_sha256"]:
            raise ValueError("Frozen pool fingerprint disagrees with metric provenance")
        attempts = frozen.get("attempts_per_anchor")
        if attempts is not None and "pools" in frozen:
            for prompt in study["prompts"]:
                actual = {str(aid): len(rows) for aid, rows in frozen["pools"][prompt].items()}
                if actual != attempts:
                    raise ValueError(f"Frozen prompt {prompt} has unmatched generation attempts")
    if (not isinstance(attempts, dict) or not attempts
            or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in attempts.values())):
        raise ValueError("Invalid generation-attempt accounting")
    return {str(key): value for key, value in sorted(attempts.items())}


def _validate_metric(record, cell, study, path):
    if any(record.get(name) != cell[name] for name in DIMENSIONS):
        raise ValueError(f"Metric identity does not match planned path: {path}")
    expected = {"budget": study["budget"], "real_count": study["original_count"],
                "total_count": study["budget"]}
    if any(record.get(name) != value for name, value in expected.items()):
        raise ValueError(f"Metric training budget differs from study: {path}")
    for metric in OUTCOMES:
        if not _valid_number(record.get(metric)) or not 0 <= record[metric] <= 1:
            raise ValueError(f"Invalid {metric}: {path}")
    for name in ("pool_sha256", "pool_signature"):
        if not isinstance(record.get(name), str) or not record[name]:
            raise ValueError(f"Missing {name}: {path}")
    selection = record.get("selection", {})
    if (selection.get("method") != cell["condition"]
            or selection.get("certified_optimal") is not True
            or selection.get("proof", {}).get("lexicographic_ties_certified") is not True):
        raise ValueError(f"Completed metric lacks a certified selection: {path}")
    if selection.get("require_teacher_flip") is not (cell["policy"] == "strict"):
        raise ValueError(f"Selection policy disagrees with metric: {path}")
    if not isinstance(selection.get("pool_sha256"), str) or not selection["pool_sha256"]:
        raise ValueError(f"Missing eligible-pool fingerprint: {path}")
    anchor_ids = [entry["anchor_id"] for entry in selection.get("per_anchor", [])]
    if len(anchor_ids) != study["original_count"] or len(set(anchor_ids)) != len(anchor_ids):
        raise ValueError(f"Invalid selected-anchor provenance: {path}")


def load_study(root):
    """Retain one row per planned cell; include only explicitly completed metrics."""
    root = Path(root)
    study = _read(root / "config.json")
    plan = planned_cells(study)
    expected = {_key(row) for row in plan}
    snapshot = _read(root / "status.json") if (root / "status.json").exists() else {}
    states = {}
    for state in snapshot.get("runs", []):
        key = _key(state)
        if key not in expected or key in states:
            raise ValueError("Unplanned or duplicate run in status snapshot")
        states[key] = state
    if snapshot.get("planned", len(plan)) != len(plan):
        raise ValueError("Status planned count differs from configuration")
    flat, completed, warnings, attempt_cache = [], [], [], {}
    for cell in plan:
        state = states.get(_key(cell), {})
        path = _metric_path(root, cell, study["budget"])
        metric = _read(path) if path.exists() else None
        metric_status = metric.get("status") if metric is not None else None
        tracker_status = state.get("status")
        status = tracker_status or ("completed" if metric_status == "completed" else "missing")
        row = dict(cell, status=status, tracker_status=tracker_status,
                   metric_status=metric_status, metrics_path=str(path),
                   error=state.get("error"), wall_seconds=state.get("wall_seconds"))
        if status == "completed" and metric_status != "completed":
            row["status"] = "missing_metrics" if metric is None else "incomplete_metrics"
            warnings.append(f"Status says completed but no completed metric exists: {path}")
        elif metric_status == "completed" and status != "completed":
            # During a live run metrics are atomically written just before the
            # tracker is updated. Wait for the next analysis snapshot to count it.
            warnings.append(f"Completed metric excluded until tracker completes: {path}")
        elif status == "completed":
            _validate_metric(metric, cell, study, path)
            record = dict(metric, metrics_path=str(path))
            record["attempts_per_anchor"] = _attempts(record, root, study, attempt_cache)
            completed.append(record)
            for key, value in record.items():
                if not isinstance(value, (dict, list)):
                    row[key] = value
            row["attempts_per_anchor"] = record["attempts_per_anchor"]
            row["eligible_pool_sha256"] = metric["selection"]["pool_sha256"]
            for key in ("objective_value", "selection_seconds", "solver_seconds", "eligible_count",
                        "mean_selected_logit_gap", "mean_pairwise_angle", "min_pairwise_angle"):
                row[f"selection_{key}"] = metric["selection"].get(key)
        flat.append(row)
    return study, flat, completed, snapshot, warnings


def summarize_rows(flat, completed):
    groups, metrics = defaultdict(list), defaultdict(list)
    for row in flat:
        groups[tuple(row[k] for k in GROUPS)].append(row)
    for row in completed:
        metrics[tuple(row[k] for k in GROUPS)].append(row)
    result = []
    for group in sorted(groups):
        planned = groups[group]
        observed = metrics[group]
        seeds = sorted(row["seed"] for row in observed)
        row = dict(zip(GROUPS, group), planned_n=len(planned), n=len(observed), seeds=seeds,
                   missing_seeds=sorted(r["seed"] for r in planned if r["seed"] not in seeds),
                   infeasible_seeds=sorted(r["seed"] for r in planned if r["status"] == "infeasible"),
                   uncertified_seeds=sorted(r["seed"] for r in planned if r["status"] == "uncertified"),
                   failed_seeds=sorted(r["seed"] for r in planned if r["status"] == "failed"),
                   status_counts=dict(sorted(Counter(r["status"] for r in planned).items())),
                   exploratory=True)
        for metric in OUTCOMES:
            row.update({f"{metric}_{name}": value for name, value in
                        _stats(r[metric] for r in observed).items()})
        for timing in ("train_seconds", "eval_seconds"):
            values = [r[timing] for r in observed if _valid_number(r.get(timing))]
            row[f"{timing}_mean"] = mean(values) if values else None
        result.append(row)
    return result


def _validate_pair(left, right, dimension):
    left_anchors = [a["anchor_id"] for a in left["selection"]["per_anchor"]]
    right_anchors = [a["anchor_id"] for a in right["selection"]["per_anchor"]]
    if left_anchors != right_anchors:
        raise ValueError("Paired runs do not use the same ordered originals")
    # The frozen raw pool contains both prompt branches, so every contrast must
    # come from the same joint snapshot even when eligible candidates differ.
    for key in ("pool_sha256", "pool_signature"):
        if left[key] != right[key]:
            raise ValueError(f"Paired runs have different frozen {key}")
    if dimension == "condition" and left["selection"]["pool_sha256"] != right["selection"]["pool_sha256"]:
        raise ValueError("Selector comparison does not use identical eligible pools")
    if dimension == "prompt":
        # Eligible pools intentionally differ across prompts. Their generation
        # effort must still match for each original, including targeted retries.
        if left.get("attempts_per_anchor") is None or right.get("attempts_per_anchor") is None:
            raise ValueError("Prompt comparison lacks generation-attempt accounting")
        if left["attempts_per_anchor"] != right["attempts_per_anchor"]:
            raise ValueError("Prompt comparison has unmatched generation attempts")


def paired_rows(study, flat, completed):
    plan_lookup = {_key(row): row for row in flat}
    metric_lookup = {_key(row): row for row in completed}
    contrasts = (("diverse_minus_boundary", "condition", "global_diverse", "global_boundary"),
                 ("paper_minus_strategy", "prompt", "paper", "strategy"),
                 ("strict_minus_nominal", "policy", "strict", "nominal"))
    result = []
    for name, dimension, left_value, right_value in contrasts:
        fixed_fields = tuple(k for k in GROUPS if k != dimension)
        groups = sorted({tuple(row[k] for k in fixed_fields) for row in flat if row[dimension] == left_value})
        for group in groups:
            fixed = dict(zip(fixed_fields, group))
            expected, shared, left_missing, right_missing = [], [], [], []
            failures = {label: [] for label in ("infeasible", "uncertified", "failed")}
            differences = {metric: [] for metric in OUTCOMES}
            for seed in sorted(study["seeds"]):
                left_key = _key(dict(fixed, seed=seed, **{dimension: left_value}))
                right_key = _key(dict(fixed, seed=seed, **{dimension: right_value}))
                if left_key not in plan_lookup or right_key not in plan_lookup:
                    continue
                expected.append(seed)
                left, right = metric_lookup.get(left_key), metric_lookup.get(right_key)
                if left is None:
                    left_missing.append(seed)
                if right is None:
                    right_missing.append(seed)
                for label in failures:
                    if any(plan_lookup[key]["status"] == label for key in (left_key, right_key)):
                        failures[label].append(seed)
                if left is None or right is None:
                    continue
                _validate_pair(left, right, dimension)
                shared.append(seed)
                for metric in OUTCOMES:
                    differences[metric].append(left[metric] - right[metric])
            if not expected:
                continue
            row = dict(fixed, contrast=name, contrast_dimension=dimension,
                       left=left_value, right=right_value, planned_n=len(expected), n=len(shared),
                       paired_seeds=shared, missing_pair_seeds=sorted(set(expected) - set(shared)),
                       left_missing_seeds=left_missing, right_missing_seeds=right_missing,
                       complete_pairing=shared == expected,
                       pairing_validation="verified" if shared else "no_completed_pairs",
                       exploratory=True)
            row.update({f"{label}_pair_seeds": seeds for label, seeds in failures.items()})
            for metric in OUTCOMES:
                stats = _stats(differences[metric])
                row.update({f"{metric}_{key}": value for key, value in stats.items()})
                row.update({f"{metric}_{key}_pp": 100 * value if value is not None else None
                            for key, value in stats.items()})
            result.append(row)
    return result


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def make_figures(paired, output):
    """Compact exploratory effect heatmaps; blanks remain visibly missing."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "savefig.dpi": 200, "pdf.fonttype": 42})
    paths = []
    destination = output / "figures"
    for contrast in sorted({row["contrast"] for row in paired if row["n"]}):
        rows = [r for r in paired if r["contrast"] == contrast]
        dimension = rows[0]["contrast_dimension"]
        label_fields = [k for k in ("generator", "prompt", "policy", "condition") if k != dimension]
        labels = sorted({tuple(r[k] for k in label_fields) for r in rows})
        datasets = sorted({r["dataset"] for r in rows})
        matrix = np.full((len(labels), len(datasets)), np.nan)
        counts = np.zeros_like(matrix, dtype=int)
        for row in rows:
            i, j = labels.index(tuple(row[k] for k in label_fields)), datasets.index(row["dataset"])
            if row["n"]:
                matrix[i, j] = row["accuracy_mean_pp"]
                counts[i, j] = row["n"]
        limit = max(float(np.nanmax(np.abs(matrix))), 1.0)
        fig, ax = plt.subplots(figsize=(8.8, 1.8 + 0.48 * len(labels)), layout="constrained")
        cmap = plt.get_cmap("RdBu").copy()
        cmap.set_bad("#ededed")
        plotted = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(datasets)), datasets)
        ax.set_yticks(range(len(labels)), [" / ".join(label) for label in labels])
        ax.set_title(contrast.replace("_", " ") + " · exploratory paired accuracy differences")
        for i in range(len(labels)):
            for j in range(len(datasets)):
                text = f"{matrix[i, j]:+.2f}\nn={counts[i, j]}" if counts[i, j] else "—\nn=0"
                color = "white" if counts[i, j] and abs(matrix[i, j]) > 0.65 * limit else "black"
                ax.text(j, i, text, ha="center", va="center", fontsize=8, color=color)
        fig.colorbar(plotted, ax=ax, label="Accuracy difference (percentage points)", shrink=0.8)
        destination.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            path = destination / f"{contrast}.{suffix}"
            fig.savefig(path)
            paths.append(str(path))
        plt.close(fig)
    return paths


def analyze(root=DEFAULT_ROOT, output=None, figures=True):
    root = Path(root)
    output = Path(output) if output is not None else root / "analysis"
    study, flat, completed, snapshot, warnings = load_study(root)
    summary = summarize_rows(flat, completed)
    paired = paired_rows(study, flat, completed)
    # Finish all validation before writing the reviewable analysis outputs.
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "run_metrics.csv", flat)
    _write_csv(output / "summary.csv", summary)
    _write_csv(output / "paired_comparisons.csv", paired)
    figure_paths = make_figures(paired, output) if figures and completed else []
    report = {"schema_version": 1, "experiment": study.get("experiment"), "source_root": str(root),
              "planned": len(flat), "completed": len(completed),
              "status_counts": dict(sorted(Counter(row["status"] for row in flat).items())),
              "status_snapshot_updated_at": snapshot.get("updated_at"),
              "summary_groups": len(summary), "paired_comparison_groups": len(paired),
              "warnings": warnings, "figures": figure_paths,
              "units": {"summary": "accuracy/macro-F1 fractions", "paired": "fraction differences; *_pp columns are percentage points"},
              "interval_method": "Exploratory two-sided 95% Student-t interval over seeds, only n >= 5; no multiple-comparison adjustment",
              "limitations": ["No imputation or duplicate padding of missing/infeasible cells.",
                              "Seed intervals condition on fixed evaluation data and generated pools.",
                              "Historical CoD/random/greedy runs are contextual and not paired controls for this study.",
                              "Prompt comparisons match generation attempts, not candidate semantic quality."],
              "config": study, "summary": summary, "paired_comparisons": paired}
    (output / "analysis.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    result = analyze(args.root, args.output, figures=not args.no_figures)
    print(json.dumps({key: result[key] for key in ("planned", "completed", "status_counts", "summary_groups", "paired_comparison_groups")}))


if __name__ == "__main__":
    main()
