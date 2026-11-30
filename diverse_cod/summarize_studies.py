"""Regenerate the study catalog and presentation statistics from portable evidence.

Run: python -m diverse_cod.summarize_studies --root . --output results/handoff
No model downloads, CUDA, training, or writes to original run records are needed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from .analyze import load_completed, summarize
from .analyze_generator_suite import (
    CONDITIONS, DATASETS, GENERATORS, ROOT, downstream_rows, quality_rows, write_csv,
)

NAMES = {
    "qwen25_15b": "Qwen2.5-1.5B", "smollm2_17b": "SmolLM2-1.7B",
    "qwen25_3b": "Qwen2.5-3B", "phi35_mini": "Phi-3.5-mini",
}
SIX_CONDITIONS = ["kd", "cod", "random_8", "diverse_8", "random_4", "diverse_4"]
PRIMARY_CONDITIONS = SIX_CONDITIONS + ["real_16", "real_8", "real_4"]
BOOTSTRAP_SEED = 20261106
BOOTSTRAP_RESAMPLES = 200_000


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def key(record):
    return tuple(record[field] for field in ("dataset", "budget", "seed", "condition"))


def grid(datasets, budgets, seeds, conditions):
    return set(product(datasets, budgets, seeds, conditions))


def scoped_inventory(root, relative, expected):
    """Count the intended scope without changing historical catch-all statuses."""
    records = load_completed(root / relative)
    observed = {key(record): record for record in records}
    status_path = root / relative / "status.json"
    raw = json.loads(status_path.read_text())["runs"] if status_path.exists() else []
    statuses = {key(record): record for record in raw}
    scope_counts = Counter()
    unresolved = []
    for cell in sorted(expected):
        status = "completed" if cell in observed else statuses.get(cell, {}).get("status", "not_run")
        if status == "completed" and cell not in observed:
            status = "missing_metrics"
        scope_counts[status] += 1
        if status != "completed":
            entry = dict(zip(("dataset", "budget", "seed", "condition"), cell))
            entry.update(status=status)
            if statuses.get(cell, {}).get("error"):
                entry["reason"] = statuses[cell]["error"]
            unresolved.append(entry)
    seed_scopes = []
    for dataset, budget, condition in sorted({(r["dataset"], r["budget"], r["condition"]) for r in records}):
        seed_scopes.append(dict(dataset=dataset, budget=budget, condition=condition,
                                seeds=sorted(r["seed"] for r in records
                                             if (r["dataset"], r["budget"], r["condition"]) ==
                                             (dataset, budget, condition))))
    return {
        "results_root": relative, "completed_metric_records": len(records),
        "expected_records_in_reported_scope": len(expected),
        "reported_scope_status_counts": dict(sorted(scope_counts.items())),
        "unresolved_reported_scope_cells": unresolved,
        "completed_outside_reported_scope": len(set(observed) - expected),
        "historical_status_counts": dict(sorted(Counter(r["status"] for r in raw).items())),
        "historical_status_records_outside_reported_scope": sum(key(r) not in expected for r in raw),
        "observed_budgets": sorted({r["budget"] for r in records}),
        "observed_seed_scopes": seed_scopes,
    }


def experiment_index(root):
    primary = scoped_inventory(root, "results/primary", grid(["sst2"], [32], range(5), PRIMARY_CONDITIONS))
    primary.update(id="primary", label_policy="teacher-verified flips",
                   purpose="Initial SST-2 fixed-budget label-efficiency experiment")
    boundary_scope = grid(["ag_news", "emotion", "trec"], [32], [0, 1], SIX_CONDITIONS)
    boundary_scope |= grid(["emotion"], [32], [2, 3, 4], ["cod", "random_4", "diverse_4"])
    boundary = scoped_inventory(root, "results/boundary_study", boundary_scope)
    boundary.update(id="boundary_study", label_policy="teacher-verified flips",
                    purpose="36 screening cells, then 9 Emotion confirmation cells")
    paper = scoped_inventory(root, "results/paper_reproduction", grid(DATASETS, [32], range(5), SIX_CONDITIONS))
    paper_core = grid(DATASETS, [8, 16, 32, 64, 128, 512], range(5), ["kd", "cod"])
    completed = {key(r) for r in load_completed(root / "results/paper_reproduction")}
    paper.update(id="paper_reproduction", label_policy="requested target labels; teacher flip diagnostic only",
                 purpose="Completed k=32 subset with random/diverse extensions; broader paper protocol incomplete",
                 broader_paper_core={"budgets": [8, 16, 32, 64, 128, 512],
                                     "conditions": ["kd", "cod"], "planned_records": len(paper_core),
                                     "completed_records": len(paper_core & completed),
                                     "unrun_records": len(paper_core - completed),
                                     "completed_extension_records": len(completed - paper_core)})
    studies = [primary, boundary, paper]
    for generator in GENERATORS:
        entry = scoped_inventory(root, f"results/generator_suite/{generator}",
                                 grid(DATASETS, [32], range(5), CONDITIONS))
        entry.update(id=f"generator_suite/{generator}",
                     label_policy="requested target labels; teacher flip diagnostic only",
                     purpose="Generator substitution with matched random/diverse pools")
        studies.append(entry)
    return {"schema_version": 1, "count_unit": "committed completed metric records, not independent experiments",
            "total_completed_metric_records": sum(s["completed_metric_records"] for s in studies),
            "note": "Historical status.json files include out-of-scope pending conditions. They are preserved unchanged. "
                    "The catalog counts the documented executed design; paper reproduction's broader core is listed separately. "
                    "Repeated KD controls across generator suites are not independent evidence for a generator effect.",
            "studies": studies}


def bootstrap_interval(values, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap needs nonempty finite paired differences")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def paired_effect(records, dataset, left, right, seeds, bootstrap=False):
    lookup = {key(r): r for r in records}
    paired = [seed for seed in seeds if (dataset, 32, seed, left) in lookup and
              (dataset, 32, seed, right) in lookup]
    differences = [100 * (lookup[(dataset, 32, seed, left)]["accuracy"] -
                          lookup[(dataset, 32, seed, right)]["accuracy"]) for seed in paired]
    stats = summarize(differences)
    output = {"dataset": dataset, "budget": 32, "contrast": f"{left} minus {right}",
              "paired_seeds": paired, "differences_pp": differences, "n": stats["n"],
              "mean_pp": stats["mean"], "sample_sd_pp": stats["sd"],
              "t_ci95_pp": [stats["ci95_low"], stats["ci95_high"]] if stats["ci95_low"] is not None else None}
    if bootstrap:
        output.update(bootstrap_ci95_pp=bootstrap_interval(differences),
                      bootstrap_resamples=BOOTSTRAP_RESAMPLES, bootstrap_seed=BOOTSTRAP_SEED,
                      bootstrap_method="paired-seed percentile, numpy.random.default_rng")
    return output


def condition_summary(records, dataset, condition, seeds):
    values = [r["accuracy"] * 100 for r in records if r["dataset"] == dataset and
              r["budget"] == 32 and r["condition"] == condition and r["seed"] in seeds]
    return dict(dataset=dataset, condition=condition, **summarize(values))


def comparability_rows(quality):
    lookup = {(r["generator"], r["dataset"]): r for r in quality}
    bands = {"surface_valid_rate": 0.05, "teacher_target_agreement": 0.05,
             "mean_normalized_edit_distance": 0.10}
    output = []
    for left, right in combinations(GENERATORS, 2):
        for dataset in DATASETS:
            row = dict(generator_a=left, generator_b=right, dataset=dataset)
            passed = []
            for metric, band in bands.items():
                a, b = lookup[(left, dataset)][metric], lookup[(right, dataset)][metric]
                difference = abs(a - b) if a is not None and b is not None else None
                within = difference is not None and difference <= band
                row[f"{metric}_absolute_difference"] = difference
                row[f"{metric}_band"] = band
                row[f"{metric}_within_band"] = within
                passed.append(within)
            row["all_bands_met"] = all(passed)
            output.append(row)
    return output


def generator_summary(downstream, quality):
    output = []
    for generator in GENERATORS:
        row = dict(generator=generator, name=NAMES[generator], contrasts={})
        for contrast in ("cod_minus_kd", "diverse_minus_random", "diverse_minus_cod"):
            cells = [r for r in downstream if r["generator"] == generator and r["condition"] == contrast]
            if len(cells) != len(DATASETS) or any(r["accuracy_mean"] is None for r in cells):
                raise ValueError(f"Incomplete dataset contrasts: {generator}/{contrast}")
            values = np.asarray([r["accuracy_mean"] * 100 for r in cells])
            row["contrasts"][contrast] = {
                "macro_mean_pp": float(values.mean()), "dataset_wins": int((values > 1e-12).sum()),
                "dataset_ties": int((np.abs(values) <= 1e-12).sum()),
                "dataset_losses": int((values < -1e-12).sum()),
                "dataset_effects": [{"dataset": c["dataset"], "mean_pp": c["accuracy_mean"] * 100,
                                     "paired_n": c["n"], "missing_seeds": json.loads(c["missing_seeds"])} for c in cells],
            }
            if contrast == "diverse_minus_random":
                test = wilcoxon(np.round(values, 12), alternative="two-sided", method="exact")
                row["diversity_wilcoxon"] = {"n_datasets": len(values), "statistic": float(test.statistic),
                                             "p_unadjusted": float(test.pvalue),
                                             "method": "two-sided exact signed-rank over six dataset mean effects; exploratory"}
        generator_quality = [r for r in quality if r["generator"] == generator]
        row["quality_macro_means"] = {metric: float(np.mean([r[metric] for r in generator_quality]))
                                      for metric in ("surface_valid_rate", "teacher_target_agreement",
                                                     "mean_normalized_edit_distance", "duplicate_rate", "token_limit_rate")}
        output.append(row)
    # Report the family correction alongside the historically reported raw p values.
    ordered = sorted(output, key=lambda r: r["diversity_wilcoxon"]["p_unadjusted"])
    running = 0.0
    for rank, row in enumerate(ordered):
        running = max(running, (len(ordered) - rank) * row["diversity_wilcoxon"]["p_unadjusted"])
        row["diversity_wilcoxon"]["p_holm_four_generators"] = min(1.0, running)
    return output


def headline_statistics(root):
    primary = load_completed(root / "results/primary")
    boundary = load_completed(root / "results/boundary_study")
    paper = load_completed(root / "results/paper_reproduction")
    downstream = [r for gen in GENERATORS for r in downstream_rows(gen, root)]
    quality = [r for gen in GENERATORS for r in quality_rows(gen, root)]
    confirmation = []
    for seed in [2, 3, 4]:
        row = {"seed": seed}
        for condition in ["cod", "random_4", "diverse_4"]:
            record = next(r for r in boundary if r["dataset"] == "emotion" and
                          r["seed"] == seed and r["condition"] == condition)
            row[condition + "_accuracy_pct"] = record["accuracy"] * 100
        row["diverse_minus_random_pp"] = row["diverse_4_accuracy_pct"] - row["random_4_accuracy_pct"]
        confirmation.append(row)
    mechanism = []
    for seed in range(5):
        row = {"seed": seed}
        for condition in ["random_4", "diverse_4"]:
            record = next(r for r in boundary if r["dataset"] == "emotion" and
                          r["seed"] == seed and r["condition"] == condition)
            row[condition + "_mean_angle_radians"] = record["selection"]["mean_pairwise_angle"]
        mechanism.append(row)
    comparisons = comparability_rows(quality)
    return {
        "schema_version": 1,
        "units": "Accuracy means and differences are percentages/percentage points; quality rates are fractions.",
        "limitations": ["All headline comparisons are exploratory; no imputation of infeasible pairs.",
                        "Seed intervals condition on fixed evaluation data and generation pools.",
                        "Three-seed confirmation bootstrap intervals are discrete and unstable; they do not establish broad generalization.",
                        "Generator means weight datasets equally; each dataset contrast uses only shared seeds.",
                        "The four generator Wilcoxon tests are shown raw and Holm-adjusted; datasets are not a random population sample.",
                        "Automatic comparability bands are diagnostics, not equivalence tests or human semantic validation.",
                        "Primary/boundary use teacher-verified flips; later suites use requested target labels. Do not pool these protocols."],
        "primary": {
            "conditions": [condition_summary(primary, "sst2", c, range(5)) for c in PRIMARY_CONDITIONS],
            "contrasts": [paired_effect(primary, "sst2", a, b, range(5)) for a, b in
                          [("cod", "kd"), ("diverse_4", "random_4"), ("diverse_8", "random_8")]],
            "source": "results/primary/*/k32/seed*/*/metrics.json"},
        "boundary": {
            "screen": [condition_summary(boundary, d, c, [0, 1]) for d in ["ag_news", "emotion", "trec"] for c in SIX_CONDITIONS],
            "screen_contrasts": [paired_effect(boundary, d, f"diverse_{n}", f"random_{n}", [0, 1])
                                 for d in ["ag_news", "emotion", "trec"] for n in [8, 4]],
            "emotion_confirmation": confirmation,
            "confirmation_effect": paired_effect(boundary, "emotion", "diverse_4", "random_4", [2, 3, 4], bootstrap=True),
            "pooled_effect": paired_effect(boundary, "emotion", "diverse_4", "random_4", range(5), bootstrap=True),
            "emotion_mechanism": mechanism,
            "source": "results/boundary_study/*/k32/seed*/*/metrics.json"},
        "paper_reproduction": {
            "conditions": [condition_summary(paper, d, c, range(5)) for d in DATASETS for c in SIX_CONDITIONS],
            "contrasts": [paired_effect(paper, d, a, b, range(5)) for d in DATASETS for a, b in
                          [("cod", "kd"), ("diverse_8", "random_8"), ("diverse_4", "random_4")]],
            "source": "results/paper_reproduction/*/k32/seed*/*/metrics.json",
            "scope": "Only budget 32 has observed results. Requested target labels with four initial candidates per anchor and targeted retries up to 40; the generator suite uses 16 initial candidates and at most 32 after one targeted retry."},
        "generators": generator_summary(downstream, quality),
        "comparability": {"dataset_pair_checks": len(comparisons),
                          "dataset_pair_checks_passing": sum(r["all_bands_met"] for r in comparisons),
                          "source": "evidence/generator_suite/*/validated/*/seed*/candidate_diagnostics.json; local full pools fallback"},
    }, comparisons


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def interval(values):
    return "unavailable (<5 pairs)" if values is None else f"[{values[0]:+.2f}, {values[1]:+.2f}]"


def write_report(path, catalog, stats):
    lines = ["# Reproducible study overview", "",
             "Generated by `python -m diverse_cod.summarize_studies --root . --output results/handoff`. "
             "The [machine-readable catalog](experiment_index.json) records scopes and missing cells; "
             "[headline statistics](headline_statistics.json) retain paired seeds, methods, and sources.", "",
             f"There are **{catalog['total_completed_metric_records']} completed metric records**. "
             "Repeated controls and shared datasets do not make these independent experiments.", "",
             table(["Study", "Completed / documented scope", "Infeasible", "Label policy"],
                   [[s["id"], f"{s['completed_metric_records']} / {s['expected_records_in_reported_scope']}",
                     s["reported_scope_status_counts"].get("infeasible", 0), s["label_policy"]] for s in catalog["studies"]]), "",
             "The paper-reproduction row describes its completed k=32 subset: 60 KD/CoD cells and 120 random/diverse "
             "extension cells. Its broader six-budget paper core has 360 planned cells, 60 completed and 300 unrun. "
             "Historical status files include extra pending conditions outside the reported study designs; this catalog preserves them without counting them as planned here.", "",
             "## Initial SST-2 experiment", "",
             table(["Condition", "Seeds", "Accuracy mean ± sample SD (%)"],
                   [[r["condition"], r["n"], f"{r['mean']:.2f} ± {r['sd']:.2f}"] for r in stats["primary"]["conditions"]]), "",
             table(["Paired contrast", "Pairs", "Mean (pp)", "Exploratory 95% t interval (pp)"],
                   [[r["contrast"], r["n"], f"{r['mean_pp']:+.2f}", interval(r["t_ci95_pp"])] for r in stats["primary"]["contrasts"]]), "",
             "The CoD−KD interval uses the same sign as the positive mean. Diversity did not improve label efficiency "
             "in this teacher-verified experiment. [Full primary results](../primary/analysis/results.md).", "",
             "## Multiclass screen and confirmation", "",
             table(["Dataset", "Contrast", "Screen mean (pp)", "Pairs"],
                   [[r["dataset"], r["contrast"], f"{r['mean_pp']:+.2f}", r["n"]] for r in stats["boundary"]["screen_contrasts"]]), "",
             table(["Emotion confirmation seed", "CoD (%)", "Random-4 (%)", "Diverse-4 (%)", "Diverse−random (pp)"],
                   [[r["seed"], f"{r['cod_accuracy_pct']:.2f}", f"{r['random_4_accuracy_pct']:.2f}",
                     f"{r['diverse_4_accuracy_pct']:.2f}", f"{r['diverse_minus_random_pp']:+.2f}"] for r in stats["boundary"]["emotion_confirmation"]]), ""]
    for label, name in [("Untouched confirmation (seeds 2–4)", "confirmation_effect"), ("Pooled screen + confirmation (seeds 0–4)", "pooled_effect")]:
        effect = stats["boundary"][name]
        lines += [f"{label}: **{effect['mean_pp']:+.2f} pp**, paired percentile bootstrap 95% interval "
                  f"**{interval(effect['bootstrap_ci95_pp'])} pp**.", ""]
    paper_conditions = {(r["dataset"], r["condition"]): r for r in stats["paper_reproduction"]["conditions"]}
    paper_contrasts = {(r["dataset"], r["contrast"]): r for r in stats["paper_reproduction"]["contrasts"]}
    paper_table = []
    for dataset in DATASETS:
        cod_delta = paper_contrasts[(dataset, "cod minus kd")]
        paper_table.append([dataset, *[f"{paper_conditions[(dataset, c)]['mean']:.2f}" for c in ["kd", "cod"]],
                            f"{cod_delta['mean_pp']:+.2f}", interval(cod_delta["t_ci95_pp"]),
                            *[f"{paper_contrasts[(dataset, f'diverse_{n} minus random_{n}')]['mean_pp']:+.2f}" for n in [8, 4]]])
    lines += [f"Bootstrap: {BOOTSTRAP_RESAMPLES:,} resamples, NumPy `default_rng({BOOTSTRAP_SEED})`. "
              "Three-seed intervals are discrete and unstable. The positive screening result did not survive confirmation. "
              "[Boundary report](../../diverse_cod/BOUNDARY_STUDY_RESULTS.md).", "",
              "## Six-dataset paper-style subset at k=32", "",
              "All entries below have five paired seeds. This subset uses requested target labels and four initial "
              "candidates per anchor, with targeted retries up to 40. The later generator suite uses 16 initial "
              "candidates, with at most 32 after one targeted retry. Both substitute local Qwen for GPT-4o. "
              "The other five budgets in the broader paper protocol were not completed.", "",
              table(["Dataset", "KD (%)", "CoD (%)", "CoD−KD (pp)", "95% t interval (pp)", "Diverse-8−random-8 (pp)", "Diverse-4−random-4 (pp)"], paper_table), "",
              "[Full paper-style results and figures](../paper_reproduction/analysis/results.md). "
              "Intervals are exploratory. This is a documented generator substitution, not exact reproduction of the published table.", "",
              "## Generator substitution", "",
              "The later generator suite uses requested target labels rather than requiring verified teacher flips. "
              "It generates 16 initial candidates per anchor and allows one targeted retry, for at most 32; "
              "random/diverse arms share the same final eligible pool. Each effect pairs seeds within a dataset, "
              "then gives each of the six datasets equal weight.", "",
              table(["Generator", "CoD−KD (pp)", "CoD wins / ties / losses", "Diverse−random (pp)", "Diversity wins / 6", "Raw Wilcoxon p", "Holm p (4 tests)"],
                    [[r["name"], f"{r['contrasts']['cod_minus_kd']['macro_mean_pp']:+.2f}",
                      " / ".join(str(r["contrasts"]["cod_minus_kd"][f"dataset_{k}"]) for k in ["wins", "ties", "losses"]),
                      f"{r['contrasts']['diverse_minus_random']['macro_mean_pp']:+.2f}",
                      r["contrasts"]["diverse_minus_random"]["dataset_wins"],
                      f"{r['diversity_wilcoxon']['p_unadjusted']:.5f}",
                      f"{r['diversity_wilcoxon']['p_holm_four_generators']:.5f}"] for r in stats["generators"]]), "",
              "The Wilcoxon tests are two-sided exact signed-rank tests over six dataset means and are exploratory. "
              "None meets 0.05 after Holm correction across the four generators. This supports generator sensitivity, "
              "not a universal diversity benefit or a refutation of the original GPT-4o experiment.", "",
              table(["Generator", "Surface valid", "Teacher target agreement", "Normalized edit", "Duplicates", "Token limit"],
                    [[r["name"], *[f"{r['quality_macro_means'][m] * 100:.1f}%" if m != "mean_normalized_edit_distance" else
                                   f"{r['quality_macro_means'][m]:.3f}" for m in ["surface_valid_rate", "teacher_target_agreement",
                                       "mean_normalized_edit_distance", "duplicate_rate", "token_limit_rate"]]] for r in stats["generators"]]), "",
              f"**{stats['comparability']['dataset_pair_checks_passing']} of {stats['comparability']['dataset_pair_checks']}** generator-pair/dataset checks meet all automatic bands "
              "(surface-valid yield ≤5 pp, teacher agreement ≤5 pp, normalized edit ≤0.10). "
              "These are diagnostics, not equivalence tests. [All comparisons](generator_comparability.csv).", "",
              "[Generator report](../generator_suite/analysis/RESULTS.md) · [Cross-generator figure](figures/generator_contrasts.png) "
              "· [PDF for slides](figures/generator_contrasts.pdf)", "", "## Interpretation limits", ""]
    lines.extend(f"- {item}" for item in stats["limitations"])
    path.write_text("\n".join(lines) + "\n")


def plot_generators(output, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    colors = ["#0072B2", "#009E73", "#E69F00", "#CC79A7"]
    for ax, contrast, title in zip(axes, ["cod_minus_kd", "diverse_minus_random"], ["CoD − KD", "Diverse-8 − Random-8"]):
        for index, row in enumerate(stats["generators"]):
            effect = row["contrasts"][contrast]
            ax.barh(index, effect["macro_mean_pp"], color=colors[index], height=.55, alpha=.8)
            ax.scatter([r["mean_pp"] for r in effect["dataset_effects"]], [index] * len(DATASETS),
                       color="#333333", s=20, zorder=3)
        ax.axvline(0, color="black", linewidth=.8)
        ax.set_title(title)
        ax.set_xlabel("Paired accuracy difference (percentage points)")
        ax.grid(axis="x", alpha=.15)
    axes[0].set_yticks(range(len(GENERATORS)), [NAMES[g] for g in GENERATORS])
    axes[0].invert_yaxis()
    fig.suptitle("Generator substitution at budget 32\nBars: equal-weight dataset means; dots: six dataset effects", fontsize=12)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "generator_contrasts.png", dpi=180)
    fig.savefig(output / "generator_contrasts.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository or fresh checkout root")
    parser.add_argument("--output", type=Path, help="Default: ROOT/results/handoff")
    parser.add_argument("--no-figures", action="store_true", help="Skip optional matplotlib figure export")
    args = parser.parse_args()
    output = args.output or args.root / "results/handoff"
    catalog = experiment_index(args.root)
    stats, comparisons = headline_statistics(args.root)
    write_json(output / "experiment_index.json", catalog)
    write_json(output / "headline_statistics.json", stats)
    write_csv(output / "generator_comparability.csv", comparisons)
    write_report(output / "headline_results.md", catalog, stats)
    if not args.no_figures:
        plot_generators(output / "figures", stats)
    print(f"wrote study catalog, headline statistics, and presentation assets to {output}")


if __name__ == "__main__":
    main()
