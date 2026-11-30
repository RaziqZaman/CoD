"""Aggregate the preregistered generator-robustness suite without imputation."""
from __future__ import annotations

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


def quality_rows(generator):
    rows = []
    for dataset in DATASETS:
        candidates = {}
        for seed in SEEDS:
            path = ROOT / "artifacts/generator_suite" / generator / "validated" / dataset / f"seed{seed}" / "eligible_pools.json"
            if not path.exists():
                raise FileNotFoundError(path)
            for pool in read(path)["pools"].values():
                for row in pool:
                    candidates[row["id"]] = row
        values = list(candidates.values())
        reasons = Counter(row.get("rejection_reason") for row in values)
        surface = [row for row in values if row.get("rejection_reason") in (None, "teacher_nonflip", "wrong_target_class")]
        agreement = [int(row.get("teacher_prediction") == row.get("requested_label")) for row in surface]
        edits = [float(row["normalized_edit_distance"]) for row in surface if row.get("normalized_edit_distance") is not None]
        limits = [bool(row.get("generation_metadata", {}).get("hit_token_limit")) for row in values]
        rows.append({"generator": generator, "dataset": dataset, "candidates": len(values),
                     "surface_valid_rate": len(surface) / len(values),
                     "teacher_target_agreement": float(np.mean(agreement)),
                     "mean_normalized_edit_distance": float(np.mean(edits)),
                     "token_limit_rate": float(np.mean(limits)),
                     "duplicate_rate": (reasons["duplicate_text"] + reasons["cross_anchor_duplicate"]) / len(values)})
    return rows


def downstream_rows(generator):
    rows = []
    for dataset in DATASETS:
        values = {}
        for condition in CONDITIONS:
            values[condition] = {seed: read(path)["accuracy"] for seed in SEEDS
                                 if (path := ROOT / "results/generator_suite" / generator / dataset / "k32" / f"seed{seed}" / condition / "metrics.json").exists()}
            observed = np.asarray(list(values[condition].values()))
            rows.append({"generator": generator, "dataset": dataset, "condition": condition,
                         "accuracy_mean": float(observed.mean()),
                         "accuracy_sd": float(observed.std(ddof=1)) if len(observed) > 1 else None,
                         "n": len(observed), "missing_seeds": json.dumps(sorted(set(SEEDS) - set(values[condition])))})
        for name, left, right in (("cod_minus_kd", "cod", "kd"),
                                  ("diverse_minus_random", "diverse_8", "random_8"),
                                  ("diverse_minus_cod", "diverse_8", "cod")):
            shared = sorted(set(values[left]) & set(values[right]))
            delta = np.asarray([values[left][seed] - values[right][seed] for seed in shared])
            rows.append({"generator": generator, "dataset": dataset, "condition": name,
                         "accuracy_mean": float(delta.mean()), "accuracy_sd": float(delta.std(ddof=1)),
                         "n": len(delta), "missing_seeds": json.dumps(sorted(set(SEEDS) - set(shared))),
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
    quality = sum((quality_rows(generator) for generator in GENERATORS), [])
    downstream = sum((downstream_rows(generator) for generator in GENERATORS), [])
    output = ROOT / "results/generator_suite/analysis"
    write_csv(output / "generator_quality.csv", quality)
    write_csv(output / "downstream.csv", downstream)
    print(f"wrote {len(quality)} quality rows and {len(downstream)} downstream rows to {output}")


if __name__ == "__main__":
    main()
