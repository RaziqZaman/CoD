"""Retrain one published student using portable saved inputs and frozen logits.

This tests the student stage; it does not regenerate CFEs or retrain a teacher.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def load_inputs(root, run_path):
    root = root.resolve()
    run_path = run_path.resolve()
    relative = str(run_path.relative_to(root))
    manifest = json.loads((root / "evidence/manifest.json").read_text())
    record = next((r for r in manifest["replay_runs"] if r["run"] == relative), None)
    if record is None:
        raise ValueError(f"No portable replay inputs for {relative}")
    entries = {f["path"]: f for f in manifest["files"]}
    loaded = []
    for key in ("training", "evaluation"):
        path = root / "evidence" / record[key]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entries[record[key]]["sha256"]:
            raise ValueError(f"Evidence checksum mismatch: {path}")
        loaded.append(json.loads(gzip.decompress(raw)))
    source = next(f for f in manifest["source_files"] if f["path"] == relative + "/run.json")
    if hashlib.sha256((run_path / "run.json").read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Published run configuration changed since evidence export")
    run = json.loads((run_path / "run.json").read_text())
    training, evaluation = loaded
    if [r["id"] for r in training] != run["training_ids"]:
        raise ValueError("Replay training IDs do not match the published selection")
    return run, training, evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run", type=Path, default=Path("results/primary/sst2/k32/seed0/kd"))
    parser.add_argument("--output", type=Path, required=True,
                        help="New empty directory, normally under ignored runs/")
    args = parser.parse_args()
    root = args.root.resolve()
    run_path = args.run if args.run.is_absolute() else root / args.run
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("--output must be new or empty; replay always trains a new student")
    published = root / "results"
    if output == published or published in output.parents:
        parser.error("Use an output outside published results/, e.g. runs/replay-primary-kd")
    run, training, evaluation = load_inputs(root, run_path)
    from .distill import distill
    from .utils import write_json
    config = dict(run["config"], save_student=False, results_dir=str(output))
    metadata = {key: run[key] for key in
                ("dataset", "budget", "seed", "condition", "real_count", "total_count", "selection")}
    metrics = distill(training, evaluation, config, output, metadata)
    original = json.loads((run_path / "metrics.json").read_text())
    comparison = {
        "source_run": str(run_path.relative_to(root)),
        "source_signature": run["signature"],
        "replay_signature": metrics["run_signature"],
        "training_examples": len(training), "evaluation_examples": len(evaluation),
        "optimizer_steps": metrics["optimizer_steps"],
        "original_accuracy": original["accuracy"], "replay_accuracy": metrics["accuracy"],
        "accuracy_difference_pp": 100 * (metrics["accuracy"] - original["accuracy"]),
        "scope": "New student training from exact saved text/labels/logits; teacher and CFE generation not repeated",
        "signature_note": "Compact inputs omit unused hidden vectors; signatures differ even when predictions match",
    }
    write_json(output / "replay_comparison.json", comparison)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
