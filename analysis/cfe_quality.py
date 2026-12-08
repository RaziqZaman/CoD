"""CFE quality analysis for the generator-robustness suite.

Reads the per-run training inputs exported to evidence/replay (exact CFE texts,
their anchors, assigned labels and frozen teacher logits) plus the per-run
metrics, and reports:

  1. How often the teacher agrees that a CFE really belongs to its assigned
     (requested) class ("flip rate"; its complement is the label-conflict rate).
  2. How close CFEs are to the teacher's decision boundary, using the teacher's
     probability of the assigned class (0.5 = on the boundary).
  3. How much each CFE changes its anchor (normalized character edit distance).
  4. Whether these quantities relate to the CoD - KD accuracy difference.
  5. Concrete good / bad CFE examples for slides.

Usage (from the repository root), seeds 0-9:
  python analysis/cfe_quality.py \
      --replay-root evidence/replay/generator_suite analysis/output/replay_seeds5-9/generator_suite \
      --results-root results/generator_suite analysis/data/generator_suite_seeds5-9 \
      --output analysis/output/cfe_quality_seeds0-9
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy import stats

CFE_CONDITIONS = ("cod", "random_8", "diverse_8")
GENERATOR_ORDER = ("qwen25_15b", "smollm2_17b", "qwen25_3b", "phi35_mini")
GENERATOR_NAMES = {
    "qwen25_15b": "Qwen2.5-1.5B",
    "smollm2_17b": "SmolLM2-1.7B",
    "qwen25_3b": "Qwen2.5-3B",
    "phi35_mini": "Phi-3.5-mini",
}
DATASET_ORDER = ("amazon", "cola", "imdb", "sst2", "yelp", "sentiment140")
# Bins for the teacher's probability of the assigned CFE label.
P_BINS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
P_BIN_LABELS = [
    "<0.1 (teacher strongly disagrees)",
    "0.1-0.3",
    "0.3-0.5 (near boundary, not flipped)",
    "0.5-0.7 (near boundary, flipped)",
    "0.7-0.9",
    ">0.9 (far past boundary)",
]


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def logit_margin(logits, label: int) -> float:
    z = np.asarray(logits, dtype=np.float64)
    return float(z[label] - np.delete(z, label).max())


def read_json(path: Path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    return json.loads(path.read_text(encoding="utf-8"))


def load_cfe_rows(replay_root: Path) -> pd.DataFrame:
    """One row per CFE used in training, with anchor text and teacher scores."""
    rows = []
    for path in sorted(replay_root.glob("*/*/k*/seed*/*/training.json.gz")):
        condition = path.parent.name
        if condition not in CFE_CONDITIONS:
            continue
        seed = int(path.parent.parent.name.removeprefix("seed"))
        budget = int(path.parent.parent.parent.name.removeprefix("k"))
        dataset = path.parent.parent.parent.parent.name
        generator = path.parent.parent.parent.parent.parent.name
        records = read_json(path)
        by_id = {r["id"]: r for r in records}
        for r in records:
            if "anchor_id" not in r:
                continue
            anchor = by_id[r["anchor_id"]]
            probs = softmax(r["teacher_logits"])
            anchor_probs = softmax(anchor["teacher_logits"])
            label = int(r["label"])
            rows.append(dict(
                generator=generator, dataset=dataset, budget=budget, seed=seed,
                condition=condition, cfe_id=r["id"], anchor_id=r["anchor_id"],
                anchor_text=anchor["text"], cfe_text=r["text"],
                anchor_label=int(anchor["label"]), cfe_label=label,
                requested_label=int(r.get("requested_label", label)),
                teacher_prediction=int(r["teacher_prediction"]),
                anchor_teacher_prediction=int(anchor["teacher_prediction"]),
                p_label=float(probs[label]),
                anchor_p_label=float(anchor_probs[int(anchor["label"])]),
                # Logit margin d = logit(training label) - best other logit. Unlike p it does
                # not saturate: p = sigmoid(d) for two classes, d = 0 is the boundary.
                margin=logit_margin(r["teacher_logits"], label),
                anchor_margin=logit_margin(anchor["teacher_logits"], int(anchor["label"])),
                norm_edit=Levenshtein.normalized_distance(anchor["text"], r["text"]),
                anchor_chars=len(anchor["text"]), cfe_chars=len(r["text"]),
            ))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No CFE training records found under {replay_root}")
    df["flipped"] = df["teacher_prediction"] == df["cfe_label"]
    df["boundary_distance"] = (df["p_label"] - 0.5).abs()
    df["p_bin"] = pd.cut(df["p_label"], bins=P_BINS, labels=P_BIN_LABELS, include_lowest=True)
    return df


def load_metrics(results_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(results_root.glob("*/*/k*/seed*/*/metrics.json")):
        m = read_json(path)
        generator = path.parent.parent.parent.parent.parent.name
        rows.append(dict(generator=generator, dataset=m["dataset"], budget=int(m["budget"]),
                         seed=int(m["seed"]), condition=m["condition"],
                         accuracy=100 * m["accuracy"], macro_f1=m["macro_f1"]))
    return pd.DataFrame(rows)


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "generator" in df:
        df["generator"] = pd.Categorical(df["generator"], GENERATOR_ORDER, ordered=True)
    if "dataset" in df:
        df["dataset"] = pd.Categorical(df["dataset"], DATASET_ORDER, ordered=True)
    return df.sort_values([c for c in ("generator", "dataset", "seed", "condition") if c in df])


def run_level(cfe: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["generator", "dataset", "budget", "seed", "condition"]
    per_run = cfe.groupby(keys, observed=True).agg(
        n_cfe=("cfe_id", "size"),
        flip_rate=("flipped", "mean"),
        mean_p_label=("p_label", "mean"),
        mean_boundary_distance=("boundary_distance", "mean"),
        mean_norm_edit=("norm_edit", "mean"),
    ).reset_index()
    per_run["conflict_rate"] = 1 - per_run["flip_rate"]
    kd = metrics[metrics["condition"] == "kd"][["generator", "dataset", "budget", "seed", "accuracy"]]
    kd = kd.rename(columns={"accuracy": "kd_accuracy"})
    out = per_run.merge(metrics, on=keys, how="left").merge(
        kd, on=["generator", "dataset", "budget", "seed"], how="left")
    out["delta_vs_kd"] = out["accuracy"] - out["kd_accuracy"]
    # A student that predicts (almost) one class has macro-F1 near 1/num_classes or lower.
    out["collapsed"] = out["macro_f1"] < 0.4
    return ordered(out)


def summarize(cfe: pd.DataFrame, runs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Quality of the CFEs actually used by CoD runs, plus CoD - KD."""
    cod_cfe = cfe[cfe["condition"] == "cod"]
    quality = cod_cfe.groupby(by, observed=True).agg(
        n_cfe=("cfe_id", "size"),
        flip_rate=("flipped", "mean"),
        mean_p_label=("p_label", "mean"),
        near_boundary_share=("p_label", lambda p: ((p >= 0.3) & (p <= 0.7)).mean()),
        far_past_boundary_share=("p_label", lambda p: (p > 0.9).mean()),
        strong_disagree_share=("p_label", lambda p: (p < 0.1).mean()),
        median_norm_edit=("norm_edit", "median"),
    )
    cod_runs = runs[runs["condition"] == "cod"]
    outcome = cod_runs.groupby(by, observed=True).agg(
        cod_minus_kd=("delta_vs_kd", "mean"),
        cod_collapse_rate=("collapsed", "mean"),
        n_runs=("seed", "size"),
    )
    return quality.join(outcome).reset_index()


def correlations(runs: pd.DataFrame) -> pd.DataFrame:
    """Run-level Spearman correlations, overall and within dataset (dataset-demeaned)."""
    rows = []
    for condition in CFE_CONDITIONS:
        sub = runs[(runs["condition"] == condition)].dropna(subset=["delta_vs_kd"]).copy()
        for metric in ("conflict_rate", "mean_boundary_distance", "mean_norm_edit"):
            rho, p = stats.spearmanr(sub[metric], sub["delta_vs_kd"])
            demeaned_x = sub[metric] - sub.groupby("dataset", observed=True)[metric].transform("mean")
            demeaned_y = sub["delta_vs_kd"] - sub.groupby("dataset", observed=True)["delta_vs_kd"].transform("mean")
            rho_w, p_w = stats.spearmanr(demeaned_x, demeaned_y)
            rows.append(dict(condition=condition, predictor=metric, n_runs=len(sub),
                             spearman_rho=rho, p_value=p,
                             within_dataset_rho=rho_w, within_dataset_p=p_w))
    return pd.DataFrame(rows)


def conflict_bins(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean CoD - KD for CoD runs grouped by their label-conflict rate."""
    cod = runs[runs["condition"] == "cod"].dropna(subset=["delta_vs_kd"]).copy()
    edges = [-0.001, 0.25, 0.5, 0.75, 1.0]
    labels = ["0-25% conflicting", "25-50%", "50-75%", "75-100%"]
    cod["conflict_bin"] = pd.cut(cod["conflict_rate"], bins=edges, labels=labels)
    return cod.groupby("conflict_bin", observed=False).agg(
        n_runs=("seed", "size"),
        mean_cod_minus_kd=("delta_vs_kd", "mean"),
        median_cod_minus_kd=("delta_vs_kd", "median"),
        collapse_rate=("collapsed", "mean"),
    ).reset_index()


def p_distribution(cfe: pd.DataFrame) -> pd.DataFrame:
    cod_cfe = cfe[cfe["condition"] == "cod"]
    table = pd.crosstab(cod_cfe["generator"], cod_cfe["p_bin"], normalize="index")
    table = table.reindex(index=[g for g in GENERATOR_ORDER if g in table.index])
    return table.reset_index()


def pick_examples(cfe: pd.DataFrame, per_kind: int = 2) -> pd.DataFrame:
    """Deterministic examples from short-text datasets, one set per generator."""
    pool = cfe[(cfe["condition"] == "cod") & cfe["dataset"].isin(["sst2", "yelp", "amazon"])
               & (cfe["anchor_chars"] <= 160)].drop_duplicates("cfe_id")
    kinds = {
        "good: flipped, near boundary, small edit":
            pool[pool["flipped"] & (pool["p_label"] <= 0.9) & (pool["norm_edit"] <= 0.3)],
        "bad: not flipped, teacher confident in original class":
            pool[(~pool["flipped"]) & (pool["p_label"] < 0.1)],
        "bad: flipped but rewritten almost entirely":
            pool[pool["flipped"] & (pool["norm_edit"] >= 0.7)],
    }
    out = []
    for generator in GENERATOR_ORDER:
        for kind, frame in kinds.items():
            frame = frame[frame["generator"] == generator].sort_values(["dataset", "seed", "cfe_id"])
            for _, r in frame.head(per_kind).iterrows():
                out.append(dict(generator=generator, kind=kind, dataset=r["dataset"], seed=r["seed"],
                                anchor_label=r["anchor_label"], cfe_label=r["cfe_label"],
                                teacher_p_cfe_label=round(r["p_label"], 3),
                                norm_edit=round(r["norm_edit"], 2),
                                anchor_text=r["anchor_text"], cfe_text=r["cfe_text"]))
    return pd.DataFrame(out)


def fmt(df: pd.DataFrame, pct_cols=(), digits=2) -> str:
    df = df.copy()
    for c in df.columns:
        if c in pct_cols:
            df[c] = (100 * df[c]).map(lambda v: f"{v:.0f}%" if pd.notna(v) else "")
        elif df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: f"{v:.{digits}f}" if pd.notna(v) else "")
    if "generator" in df:
        df["generator"] = df["generator"].map(lambda g: GENERATOR_NAMES.get(str(g), str(g)))
    return df.to_markdown(index=False)


def write_report(out: Path, cfe, runs, by_gen, by_gen_ds, corr, bins, pdist, examples, args):
    pct = ("flip_rate", "near_boundary_share", "far_past_boundary_share",
           "strong_disagree_share", "cod_collapse_rate", "collapse_rate")
    lines = [
        "# CFE quality analysis (generator suite)",
        "",
        f"Source: {', '.join(f'`{p}`' for p in args.replay_root)} (training inputs) and"
        f" {', '.join(f'`{p}`' for p in args.results_root)} (metrics).",
        f"CFEs analysed: {len(cfe)} rows across {runs[['generator','dataset','seed']].drop_duplicates().shape[0]}"
        " generator x dataset x seed cells. Tables 1-3 use the CFEs of the `cod` arm.",
        "",
        "Definitions:",
        "- **flip rate**: share of CFEs whose teacher prediction equals the label used for training"
        " (the requested counterfactual class). 1 - flip rate = label-conflict rate.",
        "- **p(label)**: teacher softmax probability (T=1) of the training label; 0.5 is the decision boundary.",
        "- **near boundary**: 0.3 <= p(label) <= 0.7. **far past boundary**: p(label) > 0.9."
        " **strong disagree**: p(label) < 0.1.",
        "- **norm edit**: character Levenshtein distance between anchor and CFE divided by the longer length.",
        "- **cod_minus_kd**: CoD accuracy minus KD accuracy on the same generator/dataset/seed (points).",
        "- **collapse**: student macro-F1 < 0.4 (predicts essentially one class).",
        "",
        "## 1. Per generator (all datasets)",
        "",
        fmt(by_gen, pct),
        "",
        "## 2. Per generator x dataset",
        "",
        fmt(by_gen_ds, pct),
        "",
        "## 3. Where CoD CFEs sit relative to the teacher boundary (share of CFEs)",
        "",
        fmt(pdist, pct_cols=tuple(P_BIN_LABELS)),
        "",
        "## 4. CoD - KD by label-conflict rate of the run (all generators, CoD runs)",
        "",
        fmt(bins, pct),
        "",
        "## 5. Run-level Spearman correlations with (arm accuracy - KD accuracy)",
        "",
        "`within_dataset_*` removes dataset means first, so it is not driven by dataset differences.",
        "",
        fmt(corr, digits=3),
        "",
        "## 6. Examples (CoD arm, short texts)",
        "",
    ]
    for _, r in examples.iterrows():
        lines += [
            f"**{GENERATOR_NAMES[r['generator']]} | {r['kind']}** ({r['dataset']}, seed {r['seed']},"
            f" label {r['anchor_label']} -> {r['cfe_label']}, teacher p(label)={r['teacher_p_cfe_label']},"
            f" norm edit={r['norm_edit']})",
            "",
            f"- anchor: {r['anchor_text']}",
            f"- CFE: {r['cfe_text']}",
            "",
        ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Several roots may be given (e.g. committed seeds 0-4 plus our rerun of seeds 5-9).
    parser.add_argument("--replay-root", nargs="+", default=[Path("evidence/replay/generator_suite")], type=Path)
    parser.add_argument("--results-root", nargs="+", default=[Path("results/generator_suite")], type=Path)
    parser.add_argument("--output", default="analysis/output/cfe_quality_seeds0-4", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    cfe = ordered(pd.concat([load_cfe_rows(r) for r in args.replay_root], ignore_index=True))
    metrics = pd.concat([load_metrics(r) for r in args.results_root], ignore_index=True)
    runs = run_level(cfe, metrics)
    by_gen = summarize(cfe, runs, ["generator"])
    by_gen_ds = summarize(cfe, runs, ["generator", "dataset"])
    corr = correlations(runs)
    bins = conflict_bins(runs)
    pdist = p_distribution(cfe)
    examples = pick_examples(cfe)

    cfe.drop(columns=["p_bin"]).to_csv(args.output / "cfe_rows.csv", index=False)
    runs.to_csv(args.output / "runs.csv", index=False)
    by_gen.to_csv(args.output / "by_generator.csv", index=False)
    by_gen_ds.to_csv(args.output / "by_generator_dataset.csv", index=False)
    corr.to_csv(args.output / "correlations.csv", index=False)
    bins.to_csv(args.output / "conflict_bins.csv", index=False)
    pdist.to_csv(args.output / "p_label_distribution.csv", index=False)
    examples.to_csv(args.output / "examples.csv", index=False)
    write_report(args.output, cfe, runs, by_gen, by_gen_ds, corr, bins, pdist, examples, args)
    print(f"Wrote {args.output / 'REPORT.md'} ({len(cfe)} CFE rows, {len(runs)} runs)")


if __name__ == "__main__":
    main()
