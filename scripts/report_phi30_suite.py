#!/usr/bin/env python3
"""Audit and report the Phi-only, five-dataset, thirty-seed extension.

Seeds 0--4 remain in their original roots, seeds 5--9 in the Phi10 suite,
and seeds 10--29 in the isolated Phi30 suite. No results are copied or imputed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = "phi35_mini"
SEED_COUNT = 30
PLANNED = 1650
PREVIOUS_SUITE = ROOT / "results/phi10_no_cola_20261204"
DATASETS = {"amazon": "Amazon", "imdb": "IMDb", "sst2": "SST-2",
            "yelp": "Yelp", "sentiment140": "Sentiment140"}
METHODS = {
    "kd": ("KD", None, None, "kd", 32),
    "paper_cod": ("Paper CoD", "paper_single", "unchecked", "cod_single", 16),
    "paper_cod_flip": ("Paper CoD + flip", "paper_single", "flip_checked", "cod_single", 16),
    "diversity_paper": ("Diversity · paper", "paper", "nominal", "global_diverse", 8),
    "diversity_custom": ("Diversity · custom", "strategy", "nominal", "global_diverse", 8),
    "boundary_paper": ("Boundary · paper", "paper", "nominal", "global_boundary", 8),
    "boundary_custom": ("Boundary · custom", "strategy", "nominal", "global_boundary", 8),
    "diversity_paper_flip": ("Diversity · paper + flip", "paper", "strict", "global_diverse", 8),
    "diversity_custom_flip": ("Diversity · custom + flip", "strategy", "strict", "global_diverse", 8),
    "boundary_paper_flip": ("Boundary · paper + flip", "paper", "strict", "global_boundary", 8),
    "boundary_custom_flip": ("Boundary · custom + flip", "strategy", "strict", "global_boundary", 8),
}
TERMINAL = {"completed", "infeasible", "uncertified"}
TRAIN_SETTINGS = ("student_model", "student_revision", "epochs", "train_batch_size",
                  "gradient_accumulation", "learning_rate", "kl_alpha", "temperature",
                  "max_length", "adam_betas", "adam_epsilon", "max_grad_norm")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def read(path, sources):
    sources.add(Path(path))
    return json.loads(Path(path).read_text())


def run_path(suite, dataset, seed, method):
    _, prompt, policy, condition, _ = METHODS[method]
    historical = seed < 5
    if 5 <= seed < 10:
        suite = PREVIOUS_SUITE
    if method == "kd":
        root = ROOT / "results/generator_suite" if historical else suite / "kd"
        return root / GENERATOR / dataset / "k32" / f"seed{seed}" / condition
    if condition == "cod_single":
        root = ROOT / "results/paper_single_20261204" if historical else suite / "single"
        return root / GENERATOR / policy / dataset / "k32" / f"seed{seed}" / condition
    root = ROOT / "results/global_selection_20261204" if historical else suite / "global"
    return root / GENERATOR / prompt / policy / dataset / "k32" / f"seed{seed}" / condition


def load_prediction_auditor():
    path = ROOT / "scripts/verify_global_study.py"
    spec = importlib.util.spec_from_file_location("phi30_prediction_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_predictions


def collect(suite, inputs):
    sources = {Path(__file__), ROOT / "scripts/verify_global_study.py"}
    rows, errors, completed_audits, failure_audits = [], [], 0, 0
    check_predictions = load_prediction_auditor()
    training_ids, configurations = {}, {}
    for dataset in DATASETS:
        evaluation_path = ROOT / "artifacts/generator_suite" / GENERATOR / "scored" / dataset / "evaluation.json"
        evaluation = read(evaluation_path, sources)
        new_evaluation_path = inputs / GENERATOR / "scored" / dataset / "evaluation.json"
        if new_evaluation_path.exists():
            new_evaluation = read(new_evaluation_path, sources)
            require(evaluation == new_evaluation, f"{dataset}: evaluation changed in the extension")
        for seed in range(SEED_COUNT):
            for method, (label, prompt, policy, condition, original_count) in METHODS.items():
                path = run_path(suite, dataset, seed, method)
                record = dict(generator=GENERATOR, dataset=dataset, seed=seed, method=method,
                              method_label=label, prompt=prompt, policy=policy, condition=condition,
                              original_count=original_count, counterfactual_count=32-original_count,
                              budget=32, source="historical" if seed < 5 else "phi10_extension" if seed < 10 else "extension",
                              run_directory=relative(path), status="pending", accuracy_percent=None,
                              macro_f1_percent=None, agreement_percent=None, n_eval=None,
                              optimizer_steps=None, train_seconds=None, eval_seconds=None,
                              prediction_audit="not_applicable", error="")
                try:
                    metrics_path, failure_path = path / "metrics.json", path / "failure.json"
                    if metrics_path.exists():
                        metrics = read(metrics_path, sources)
                        run = read(path / "run.json", sources)
                        require(metrics["status"] == "completed", f"{path}: metrics not completed")
                        for key, expected in (("dataset", dataset), ("seed", seed), ("condition", condition),
                                              ("budget", 32), ("real_count", original_count), ("total_count", 32)):
                            require(metrics[key] == run[key] == expected, f"{path}: incorrect {key}")
                        if method != "kd":
                            require(metrics["generator"] == run["generator"] == GENERATOR, f"{path}: wrong generator")
                            require(metrics["prompt"] == run["prompt"] == prompt, f"{path}: wrong prompt")
                            require(metrics["policy"] == run["policy"] == policy, f"{path}: wrong policy")
                        require(metrics["run_signature"] == run["signature"], f"{path}: run signature differs")
                        require(metrics["optimizer_steps"] == run["optimizer_steps"] == 40, f"{path}: wrong optimizer budget")
                        require(len(run["training_ids"]) == len(set(run["training_ids"])) == 32, f"{path}: wrong training IDs")
                        configurations[(dataset, seed, method)] = run["config"]
                        training_ids[(dataset, seed, method)] = run["training_ids"][:original_count]
                        prediction_path = path / "predictions.npz"
                        require(prediction_path.exists(), f"{path}: missing prediction archive")
                        sources.add(prediction_path)
                        check_predictions(path, evaluation, metrics)
                        if method != "kd":
                            training = read(path / "training.json", sources)
                            require([r["id"] for r in training] == run["training_ids"], f"{path}: training order differs")
                            originals = {r["id"]: r for r in training[:original_count]}
                            cfes = training[original_count:]
                            expected_quota = 1 if condition == "cod_single" else 3
                            require(Counter(r["anchor_id"] for r in cfes) == Counter({k: expected_quota for k in originals}),
                                    f"{path}: per-original quota differs")
                            if policy in {"strict", "flip_checked"}:
                                require(all(r["teacher_prediction"] != originals[r["anchor_id"]]["teacher_prediction"] for r in cfes),
                                        f"{path}: flip-required data contains a non-flip")
                            if policy == "strict":
                                require(all(r["teacher_prediction"] == r["requested_label"] for r in cfes), f"{path}: target disagreement")
                            if condition == "cod_single":
                                require(all(r["text"] == r["raw_generation"] and
                                            r["source_label"] == originals[r["anchor_id"]]["label"] and
                                            r["label"] == 1-originals[r["anchor_id"]]["label"] for r in cfes),
                                        f"{path}: single-output protocol differs")
                            else:
                                selection = metrics["selection"]
                                require(selection["certified_optimal"] and selection["proof"]["certified_optimal"],
                                        f"{path}: no optimality certificate")
                        record.update(status="completed", accuracy_percent=metrics["accuracy"]*100,
                                      macro_f1_percent=metrics["macro_f1"]*100, agreement_percent=metrics["agreement"]*100,
                                      n_eval=metrics["n_eval"], optimizer_steps=metrics["optimizer_steps"],
                                      train_seconds=metrics.get("train_seconds"), eval_seconds=metrics.get("eval_seconds"),
                                      prediction_audit="verified")
                        completed_audits += 1
                    elif failure_path.exists():
                        failure = read(failure_path, sources)
                        for key, expected in (("dataset", dataset), ("seed", seed), ("condition", condition)):
                            require(failure[key] == expected, f"{path}: failure {key} differs")
                        if method != "kd":
                            require(failure["generator"] == GENERATOR and failure["policy"] == policy, f"{path}: failure identity differs")
                        if condition != "cod_single" and method != "kd":
                            require(failure["prompt"] == prompt, f"{path}: failure prompt differs")
                        require(bool(failure.get("error")), f"{path}: failure reason missing")
                        record.update(status=failure["status"], error=failure["error"])
                        if failure["status"] in {"infeasible", "uncertified"}:
                            failure_audits += 1
                        if failure["status"] == "infeasible" and condition == "cod_single":
                            require(policy == "flip_checked" and 0 <= failure["flip_count"] < 16,
                                    f"{path}: invalid single-output infeasibility")
                except Exception as exc:
                    errors.append(f"{dataset}/seed{seed}/{method}: {exc}")
                    record.update(status="audit_failed", error=str(exc))
                rows.append(record)

    for (dataset, seed, method), ids in training_ids.items():
        kd_ids = training_ids.get((dataset, seed, "kd"))
        if kd_ids is not None and ids != kd_ids[:len(ids)]:
            errors.append(f"{dataset}/seed{seed}/{method}: originals differ from KD prefix")
        config = configurations[(dataset, seed, method)]
        reference = configurations.get((dataset, 0, "kd"))
        if reference is not None:
            for key in TRAIN_SETTINGS:
                if config.get(key) != reference.get(key):
                    errors.append(f"{dataset}/seed{seed}/{method}: training setting {key} changed")
    require(len(rows) == PLANNED, "planned matrix is not 11 methods x 5 datasets x 30 seeds")
    require(len({(r['dataset'], r['seed'], r['method']) for r in rows}) == PLANNED, "duplicate planned cells")
    return rows, sources, errors, completed_audits, failure_audits


def statistics(values):
    values = list(values)
    result = {"n": len(values), "mean": mean(values) if values else None,
              "sd": stdev(values) if len(values) >= 2 else None, "ci95_low": None, "ci95_high": None}
    if len(values) >= 2:
        half = float(t.ppf(.975, len(values)-1)) * result["sd"] / math.sqrt(len(values))
        result.update(ci95_low=result["mean"]-half, ci95_high=result["mean"]+half)
    return result


def summarize(rows):
    lookup = {(r["dataset"], r["seed"], r["method"]): r for r in rows}
    summary, paired = [], []
    for method, (label, prompt, policy, _, original_count) in METHODS.items():
        for dataset in DATASETS:
            group = [lookup[(dataset, seed, method)] for seed in range(SEED_COUNT)]
            completed = [r for r in group if r["status"] == "completed"]
            counts = Counter(r["status"] for r in group)
            row = dict(generator=GENERATOR, dataset=dataset, method=method, method_label=label,
                       prompt=prompt, policy=policy, original_count=original_count,
                       counterfactual_count=32-original_count, planned_seeds=SEED_COUNT,
                       completed_seeds=[r["seed"] for r in completed], n_completed=len(completed),
                       n_infeasible=counts["infeasible"], n_uncertified=counts["uncertified"],
                       n_pending=sum(v for k, v in counts.items() if k not in TERMINAL))
            for metric in ("accuracy", "macro_f1", "agreement"):
                stats = statistics(r[f"{metric}_percent"] for r in completed)
                row.update({f"{metric}_{key}_percent": value for key, value in stats.items() if key != "n"})
            matched = [r for r in completed if lookup[(dataset, r["seed"], "kd")]["status"] == "completed"]
            differences = [r["accuracy_percent"]-lookup[(dataset, r["seed"], "kd")]["accuracy_percent"] for r in matched]
            delta_stats = statistics(differences)
            row.update(paired_n=len(matched), paired_seeds=[r["seed"] for r in matched],
                       matched_kd_accuracy_percent=mean(lookup[(dataset, r["seed"], "kd")]["accuracy_percent"] for r in matched) if matched else None)
            row.update({f"delta_vs_kd_{key}_pp": value for key, value in delta_stats.items() if key != "n"})
            paper_matched = [r for r in completed if lookup[(dataset, r["seed"], "paper_cod")]["status"] == "completed"]
            method_mean = mean(r["accuracy_percent"] for r in paper_matched) if paper_matched else None
            paper_mean = mean(lookup[(dataset, r["seed"], "paper_cod")]["accuracy_percent"] for r in paper_matched) if paper_matched else None
            row.update(paper_cod_paired_n=len(paper_matched),
                       paper_cod_paired_seeds=[r["seed"] for r in paper_matched],
                       matched_method_accuracy_vs_paper_cod_percent=method_mean,
                       matched_paper_cod_accuracy_percent=paper_mean,
                       relative_gain_vs_paper_cod_percent=100*(method_mean/paper_mean-1) if paper_mean else None)
            summary.append(row)
            paired.append({k: row[k] for k in ("generator", "dataset", "method", "method_label", "paired_n", "paired_seeds", "matched_kd_accuracy_percent",
                                               "delta_vs_kd_mean_pp", "delta_vs_kd_sd_pp", "delta_vs_kd_ci95_low_pp", "delta_vs_kd_ci95_high_pp")})
    return summary, paired


def paired_comparisons(rows):
    """Observed paired effects and unadjusted two-sided tests against each baseline."""
    lookup = {(r["dataset"], r["seed"], r["method"]): r for r in rows}
    comparisons = []
    for baseline in ("kd", "paper_cod", "paper_cod_flip"):
        for method in METHODS:
            if method == baseline:
                continue
            for dataset in DATASETS:
                seeds = [seed for seed in range(SEED_COUNT)
                         if lookup[(dataset, seed, method)]["status"] == "completed"
                         and lookup[(dataset, seed, baseline)]["status"] == "completed"]
                values = [lookup[(dataset, seed, method)]["accuracy_percent"]
                          - lookup[(dataset, seed, baseline)]["accuracy_percent"]
                          for seed in seeds]
                stats = statistics(values)
                valid = stats["n"] >= 2 and stats["sd"] > 0
                statistic = stats["mean"] / (stats["sd"] / math.sqrt(stats["n"])) if valid else None
                p_value = float(2 * t.sf(abs(statistic), stats["n"]-1)) if valid else None
                comparisons.append(dict(
                    generator=GENERATOR, dataset=dataset, method=method,
                    method_label=METHODS[method][0], baseline=baseline,
                    paired_n=stats["n"], paired_seeds=seeds,
                    mean_difference_pp=stats["mean"], sd_difference_pp=stats["sd"],
                    ci95_low_pp=stats["ci95_low"], ci95_high_pp=stats["ci95_high"],
                    t_statistic=statistic, p_two_sided=p_value,
                    multiplicity_adjustment="none",
                    test_note="Observed completed pairs" if valid else
                              "Student t test unavailable: fewer than two pairs or zero sample variance"))
    return comparisons


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def render(summary, output, complete, kind="accuracy_delta"):
    combined = kind == "accuracy_delta_ci95"
    show_relative = kind == "accuracy_delta"
    width, height = (18.4, 14.0) if combined else (15.9, 12.4 if show_relative else 11.7)
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    navy, muted, positive, negative = "#173047", "#5B6D7C", "#117762", "#B04B43"
    left, right, name_width = .5, width-.5, 3.4
    col_width = (right-left-name_width)/5
    centers = [left+name_width+col_width*(i+.5) for i in range(5)]

    def text(x, y, value, size=11, color=navy, **kwargs):
        ax.text(x, y, value, fontsize=size, color=color, va="center", **kwargs)

    def rect(y, h, color):
        ax.add_patch(Rectangle((left, y), right-left, h, facecolor=color, edgecolor="none"))

    subtitles = {
        "accuracy_delta": "Accuracy %  (paired Δ vs KD, pp)  ·  [Relative gain vs paper CoD, %]",
        "accuracy_delta_ci95": "Accuracy %  (paired Δ vs KD, percentage points)  ·  95% confidence intervals shown below",
        "accuracy_ci95": "Accuracy %  [95% confidence interval across seeds]",
        "paired_delta_ci95": "Paired accuracy difference vs KD, percentage points  [95% confidence interval]",
    }
    tag = "OBSERVED RESULTS" if complete else "IN PROGRESS · PARTIAL RESULTS"
    text(left, .38, "COUNTERFACTUAL DISTILLATION  /  " + tag, size=10, color=muted, weight="bold")
    text(left, .91, "Phi-3.5 Mini · 30-seed suite", size=26, weight="bold")
    text(left, 1.40, subtitles[kind], size=12.5, color=muted)
    text(left, 1.74, "Five datasets · CoLA excluded · 32 training examples per run · Seeds 0–29", size=11, color=muted)
    rect(2.12, .59, navy)
    text(left+.16, 2.415, "Configuration", size=12, color="white", weight="bold")
    for center, label in zip(centers, DATASETS.values()):
        text(center, 2.415, label, size=12, color="white", weight="bold", ha="center")

    lookup = {(r["method"], r["dataset"]): r for r in summary}
    best_accuracy = {
        dataset: max((r["accuracy_mean_percent"] for r in summary
                      if r["dataset"] == dataset and r["n_completed"]), default=None)
        for dataset in DATASETS
    }
    y, row_h = 2.71, .70 if combined else .57 if show_relative else .49
    groups = [("BASELINES", list(METHODS)[:3]), ("GLOBAL SELECTION · NO FLIP REQUIRED", list(METHODS)[3:7]),
              ("GLOBAL SELECTION · TEACHER FLIP REQUIRED", list(METHODS)[7:])]
    for label, methods in groups:
        rect(y, .31, "#E6EEF4")
        text(left+.16, y+.155, label, size=9.5, weight="bold")
        y += .31
        for index, method in enumerate(methods):
            rect(y, row_h, "#F7F9FB" if index % 2 == 0 else "white")
            text(left+.16, y+row_h/2, METHODS[method][0], size=11)
            for center, dataset in zip(centers, DATASETS):
                row = lookup[(method, dataset)]
                n = row["n_completed"] if kind != "paired_delta_ci95" else row["paired_n"]
                best = (row["n_completed"] > 0 and math.isclose(
                    row["accuracy_mean_percent"], best_accuracy[dataset], rel_tol=0, abs_tol=1e-9))
                weight = "bold" if best else "normal"
                if n == 0:
                    value = "Infeasible · 0/30" if row["n_infeasible"] == SEED_COUNT else "No completed runs"
                    text(center, y+(.33 if combined else .21), value, size=10, color=muted, ha="center")
                    if row["n_pending"]:
                        text(center, y+.38, f"{row['n_pending']} pending", size=8.5, color=muted, ha="center")
                    continue
                if kind in {"accuracy_delta", "accuracy_delta_ci95"}:
                    if method == "kd":
                        text(center, y+.20, f"{row['accuracy_mean_percent']:.2f}", size=12, weight=weight, ha="center")
                    else:
                        text(center-.04, y+.20, f"{row['accuracy_mean_percent']:.2f}", size=11.5, weight=weight, ha="right")
                        delta = row["delta_vs_kd_mean_pp"]
                        value = f"({delta:+.2f})" if delta is not None else "(Δ pending)"
                        color = positive if delta is not None and delta > 0 else negative if delta is not None and delta < 0 else muted
                        text(center+.04, y+.20, value, size=10.5, weight=weight, color=color, ha="left")
                    if combined:
                        low, high = row["accuracy_ci95_low_percent"], row["accuracy_ci95_high_percent"]
                        interval = f"Acc CI [{low:.2f}, {high:.2f}]" if low is not None else "Acc CI unavailable"
                        text(center, y+.40, interval, size=9.0, color=muted, ha="center")
                        if method != "kd":
                            low, high = row["delta_vs_kd_ci95_low_pp"], row["delta_vs_kd_ci95_high_pp"]
                            interval = f"Δ CI [{low:+.2f}, {high:+.2f}]" if low is not None else "Δ CI unavailable"
                            if n < SEED_COUNT:
                                interval += f" · n={n}/30"
                            text(center, y+.58, interval, size=8.5, color=muted, ha="center")
                        elif n < SEED_COUNT:
                            text(center, y+.58, f"n={n}/30", size=8.5, color=muted, ha="center")
                    elif show_relative:
                        gain = row["relative_gain_vs_paper_cod_percent"]
                        value = f"[{gain:+.2f}%]" if gain is not None else "[Gain unavailable]"
                        if n < SEED_COUNT:
                            value += f" · n={n}/30"
                        if row["paper_cod_paired_n"] != n:
                            value += f" · paired n={row['paper_cod_paired_n']}"
                        text(center, y+.42, value, size=9.5, weight=weight, color=muted, ha="center")
                    elif n < SEED_COUNT:
                        text(center, y+.39, f"n={n}/30", size=8.5, color=muted, ha="center")
                else:
                    prefix, suffix = ("accuracy", "percent") if kind == "accuracy_ci95" else ("delta_vs_kd", "pp")
                    value, low, high = (row[f"{prefix}_{key}_{suffix}"] for key in ("mean", "ci95_low", "ci95_high"))
                    text(center, y+.15, f"{value:+.2f}" if kind == "paired_delta_ci95" else f"{value:.2f}", size=11.5, weight=weight,
                         ha="center", color=positive if kind == "paired_delta_ci95" and value > 0 else negative if kind == "paired_delta_ci95" and value < 0 else navy)
                    interval = f"[{low:.2f}, {high:.2f}]" if low is not None else "CI unavailable"
                    interval += f" · n={n}" if n < SEED_COUNT else ""
                    text(center, y+.355, interval, size=8.5, color=muted, ha="center")
            ax.plot([left, right], [y+row_h, y+row_h], lw=.5, color="#E4EBF0")
            y += row_h

    notes = [
        "Bold marks the highest observed mean accuracy per dataset, including ties. Seed subsets differ; bold does not establish statistical superiority.",
        "Unmarked cells use all 30 seeds. n is the number of completed runs; infeasible runs are retained as outcomes and are never imputed.",
        "Δ is averaged over matched completed method/KD seeds. For partial results, it may differ from subtracting the displayed KD mean.",
        "KD: 32 originals. Paper CoD: 16 originals + 16 single greedy outputs. Global methods: 8 originals + 24 selected counterfactuals.",
        "Paper CoD uses ground-truth source labels; global paper/custom pools use teacher source labels and repeated stochastic generation.",
        "Flip CoD requires all 16 outputs to flip without resampling. Strict global selection requires flips plus target-class agreement.",
        "95% intervals use Student’s t across completed seeds (n≥2), unadjusted for multiple comparisons; very small n gives unstable intervals.",
        "These t intervals are unbounded: small-sample accuracy limits can extend outside 0–100%. A single completed seed has no estimable interval.",
        "Colors describe point differences only. Seeds 0–9 are reused unchanged; new seeds 10–29 use the same frozen data and teachers.",
    ]
    if kind == "accuracy_delta":
        notes = [line for line in notes if not line.startswith(("95% intervals", "These t intervals"))]
        notes.insert(3, "[x%] = 100 × (method mean / paper CoD mean − 1), using matching completed seeds; paper CoD is the unchecked baseline throughout.")
    footer = y+.33
    ax.plot([left, right], [footer-.14, footer-.14], lw=.8, color="#B7C4CF")
    for line in notes:
        text(left, footer, line, size=8.9, color=muted)
        footer += .235
    require(footer < height-.1, "table footer clipped")
    for extension in ("png", "pdf"):
        fig.savefig(output/f"{kind}.{extension}", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", "--root", dest="suite_root", type=Path,
                        default=ROOT/"results/phi30_no_cola_20261207")
    parser.add_argument("--inputs-root", type=Path, default=ROOT/"artifacts/phi30_no_cola_20261207/inputs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    suite = args.suite_root.resolve()
    output = (args.output or suite/"analysis").resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, sources, errors, completed_audits, failure_audits = collect(suite, args.inputs_root.resolve())
    counts = dict(Counter(r["status"] for r in rows))
    complete = all(r["status"] in TERMINAL for r in rows)
    audit = dict(created_at=datetime.now(timezone.utc).isoformat(), planned=PLANNED, complete=complete,
                 ok=not errors and (complete or args.allow_incomplete), counts=counts,
                 completed_predictions_verified=completed_audits, terminal_failures_verified=failure_audits,
                 errors=errors, source_sha256={relative(p): sha256(p) for p in sorted(sources)},
                 statistical_method="Two-sided 95% Student t intervals across completed seeds for n>=2; paired differences against KD, paper CoD, and paper CoD + flip on shared completed seeds; two-sided paired t p-values when sample variance is positive; no multiplicity correction.",
                 relative_gain_method="100 * (mean method accuracy / mean unchecked paper CoD accuracy - 1), with both means computed on shared completed seeds; undefined for no matched seeds or a zero baseline.")
    (output/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    write_csv(output/"run_metrics.csv", rows)
    require(not errors, f"Reporting audit failed: {errors[:5]}")
    require(complete or args.allow_incomplete, f"Suite is incomplete: {counts}; use --allow-incomplete for visibly provisional tables")
    summary, paired = summarize(rows)
    write_csv(output/"summary.csv", summary)
    write_csv(output/"paired_vs_kd.csv", paired)
    write_csv(output/"paired_comparisons.csv", paired_comparisons(rows))
    for kind in ("accuracy_delta", "accuracy_delta_ci95", "accuracy_ci95", "paired_delta_ci95"):
        render(summary, output, complete, kind)
    print(json.dumps({k: v for k, v in audit.items() if k != "source_sha256"}, indent=2))
    print(f"Saved tables and audited data: {output}")


if __name__ == "__main__":
    main()
