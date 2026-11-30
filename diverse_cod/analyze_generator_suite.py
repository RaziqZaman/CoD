"""Aggregate the preregistered generator-robustness suite without imputation."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GENERATORS = ["qwen25_15b", "smollm2_17b", "qwen25_3b", "phi35_mini"]
DATASETS = ["amazon", "cola", "imdb", "sst2", "yelp", "sentiment140"]
CONDITIONS = ["kd", "cod", "random_8", "diverse_8"]
SEEDS = range(5)


def read(path):
    return json.loads(path.read_text())


def candidate_rows(root, generator, dataset, seed):
    """Prefer the portable diagnostics; full local pools are a compatible fallback."""
    relative = Path(generator) / "validated" / dataset / f"seed{seed}"
    portable = Path(root) / "evidence/generator_suite" / relative / "candidate_diagnostics.json"
    if portable.exists():
        return read(portable)["candidates"]
    original = Path(root) / "artifacts/generator_suite" / relative / "eligible_pools.json"
    if original.exists():
        return [row for pool in read(original)["pools"].values() for row in pool]
    raise FileNotFoundError(
        f"Missing candidate diagnostics: {portable}. Full local pool fallback: {original}. "
        "Use --section downstream to analyze committed metrics without candidate evidence.")


def quality_rows(generator, root=ROOT, datasets=DATASETS, seeds=SEEDS):
    rows = []
    for dataset in datasets:
        candidates = {}
        for seed in seeds:
            for row in candidate_rows(root, generator, dataset, seed):
                candidates[row["id"]] = row
        values = list(candidates.values())
        if not values:
            raise ValueError(f"No candidates for {generator}/{dataset}")
        reasons = Counter(row.get("rejection_reason") for row in values)
        surface = [row for row in values if row.get("rejection_reason") in (None, "teacher_nonflip", "wrong_target_class")]
        agreement = [int(row.get("teacher_prediction") == row.get("requested_label")) for row in surface]
        edits = [float(row["normalized_edit_distance"]) for row in surface if row.get("normalized_edit_distance") is not None]
        limits = [bool(row.get("generation_metadata", {}).get("hit_token_limit")) for row in values]
        rows.append({"generator": generator, "dataset": dataset, "candidates": len(values),
                     "surface_valid_rate": len(surface) / len(values),
                     "teacher_target_agreement": float(np.mean(agreement)) if agreement else None,
                     "mean_normalized_edit_distance": float(np.mean(edits)) if edits else None,
                     "token_limit_rate": float(np.mean(limits)),
                     "duplicate_rate": (reasons["duplicate_text"] + reasons["cross_anchor_duplicate"]) / len(values)})
    return rows


def downstream_rows(generator, root=ROOT, datasets=DATASETS, seeds=SEEDS):
    rows = []
    seeds = tuple(seeds)
    for dataset in datasets:
        values = {}
        for condition in CONDITIONS:
            values[condition] = {}
            for seed in seeds:
                path = Path(root) / "results/generator_suite" / generator / dataset / "k32" / f"seed{seed}" / condition / "metrics.json"
                if not path.exists():
                    continue
                record = read(path)
                if record.get("status", "completed") != "completed":
                    continue
                accuracy = float(record["accuracy"])
                if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
                    raise ValueError(f"Invalid accuracy in {path}")
                values[condition][seed] = accuracy
            observed = np.asarray(list(values[condition].values()))
            rows.append({"generator": generator, "dataset": dataset, "condition": condition,
                         "accuracy_mean": float(observed.mean()) if len(observed) else None,
                         "accuracy_sd": float(observed.std(ddof=1)) if len(observed) > 1 else None,
                         "n": len(observed), "missing_seeds": json.dumps(sorted(set(seeds) - set(values[condition])))})
        for name, left, right in (("cod_minus_kd", "cod", "kd"),
                                  ("diverse_minus_random", "diverse_8", "random_8"),
                                  ("diverse_minus_cod", "diverse_8", "cod")):
            shared = sorted(set(values[left]) & set(values[right]))
            delta = np.asarray([values[left][seed] - values[right][seed] for seed in shared])
            rows.append({"generator": generator, "dataset": dataset, "condition": name,
                         "accuracy_mean": float(delta.mean()) if len(delta) else None,
                         "accuracy_sd": float(delta.std(ddof=1)) if len(delta) > 1 else None,
                         "n": len(delta), "missing_seeds": json.dumps(sorted(set(seeds) - set(shared))),
                         "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()),
                         "losses": int((delta < 0).sum())})
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository or fresh checkout root")
    parser.add_argument("--output", type=Path, help="Output directory (default: ROOT/results/generator_suite/analysis)")
    parser.add_argument("--section", choices=["downstream", "quality", "all"], default="all")
    args = parser.parse_args()
    output = args.output or args.root / "results/generator_suite/analysis"
    if args.section in ("downstream", "all"):
        rows = [row for generator in GENERATORS for row in downstream_rows(generator, args.root)]
        write_csv(output / "downstream.csv", rows)
        print(f"wrote {len(rows)} downstream rows to {output / 'downstream.csv'}")
    if args.section in ("quality", "all"):
        rows = [row for generator in GENERATORS for row in quality_rows(generator, args.root)]
        write_csv(output / "generator_quality.csv", rows)
        print(f"wrote {len(rows)} quality rows to {output / 'generator_quality.csv'}")


if __name__ == "__main__":
    main()
