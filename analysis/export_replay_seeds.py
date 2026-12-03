"""Export the exact training inputs of our extra-seed runs in evidence/replay format.

Same record selection as scripts/export_evidence.py (run.json training_ids looked up
in the scored anchors and eligible CFE pools; requested label used when the config
does not require a teacher flip), but it only writes the replay training files and
puts them outside evidence/, so the teammate's committed evidence is untouched.

Usage:
  python analysis/export_replay_seeds.py --results runs/generator_suite \
      --output analysis/output/replay_seeds5-9/generator_suite
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

KEYS = ("id", "text", "label", "teacher_logits", "teacher_prediction", "teacher_model",
        "teacher_revision", "teacher_label_order", "teacher_max_length", "anchor_id",
        "requested_label", "source_split")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(results: Path, output: Path, repo: Path):
    cache_key, cache_rows = None, None
    written = 0
    for run_path in sorted(results.glob("*/*/k*/seed*/*/run.json")):
        if not (run_path.parent / "metrics.json").exists():
            continue
        run = read(run_path)
        cfg, dataset, seed = run["config"], run["dataset"], run["seed"]
        artifacts = repo / cfg["artifacts_dir"]
        key = (str(artifacts), dataset, seed)
        if key != cache_key:
            rows = {r["id"]: r for r in read(artifacts / "scored" / dataset / f"seed{seed}.json")}
            pool_path = artifacts / "validated" / dataset / f"seed{seed}" / "eligible_pools.json"
            if pool_path.exists():
                for pool in read(pool_path)["pools"].values():
                    rows.update({r["id"]: r for r in pool})
            cache_key, cache_rows = key, rows
        training = []
        for record_id in run["training_ids"]:
            row = {k: cache_rows[record_id][k] for k in KEYS if k in cache_rows[record_id]}
            if not cfg.get("require_teacher_flip", True) and "requested_label" in row:
                row["label"] = int(row["requested_label"])
            training.append(row)
        target = output / run_path.parent.relative_to(results) / "training.json.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(gzip.compress(json.dumps(training).encode("utf-8"), mtime=0))
        written += 1
    print(f"Wrote {written} training files to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="runs/generator_suite", type=Path)
    parser.add_argument("--output", default="analysis/output/replay_seeds5-9/generator_suite", type=Path)
    parser.add_argument("--repo", default=".", type=Path)
    args = parser.parse_args()
    export(args.results, args.output, args.repo)


if __name__ == "__main__":
    main()
