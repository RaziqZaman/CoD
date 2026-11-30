#!/usr/bin/env python3
"""Export compact, deterministic research evidence; never copy model weights.

Run on the original research checkout, where ignored artifacts still exist.
Consumers only need the resulting evidence/ directory, not those caches.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact_record(row):
    """Keep exact inputs consumed by distill(), without large hidden vectors."""
    keys = ("id", "text", "label", "teacher_logits", "teacher_prediction",
            "teacher_model", "teacher_revision", "teacher_label_order",
            "teacher_max_length", "anchor_id", "requested_label", "source_split")
    return {key: row[key] for key in keys if key in row}


def export(root, destination):
    root, destination = root.resolve(), destination.resolve()
    entries, replay_runs, sources = [], [], {}

    def provenance(path):
        relative = str(path.relative_to(root))
        if relative not in sources:
            sources[relative] = {"path": relative, "sha256": digest(path),
                                 "bytes": path.stat().st_size}
        return relative

    def write(relative, value=None, raw=None, source_paths=()):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = raw if raw is not None else (json.dumps(value, sort_keys=True,
                            separators=(",", ":"), allow_nan=False) + "\n").encode()
        if target.suffix == ".gz":
            data = gzip.compress(data, compresslevel=9, mtime=0)
        target.write_bytes(data)
        entries.append({"path": str(relative), "sha256": digest(target),
                        "bytes": len(data), "sources": [provenance(p) for p in source_paths]})

    # Preserve original manifests exactly, including limitations in old provenance.
    for source in sorted((root / "artifacts").rglob("*.json")):
        if source.name not in ("manifest.json", "training_manifest.json",
                                "feasibility.json", "validation_summary.json"):
            continue
        relative = Path("provenance") / source.relative_to(root / "artifacts")
        write(relative, raw=source.read_bytes(), source_paths=[source])

    for source in sorted((root / "artifacts").rglob("qualitative_audit.csv")):
        relative = Path("audits") / source.relative_to(root / "artifacts")
        write(relative, raw=source.read_bytes(), source_paths=[source])

    # Compact diagnostics preserve every candidate and all aggregation inputs.
    for source in sorted((root / "artifacts").rglob("eligible_pools.json")):
        pools = read(source)["pools"]
        candidates = []
        for anchor_id in sorted(pools):
            for row in pools[anchor_id]:
                keys = ("id", "anchor_id", "text", "valid", "rejection_reason",
                        "quality_failure", "teacher_prediction", "requested_label",
                        "original_label", "original_teacher_prediction",
                        "normalized_edit_distance", "edit_distance", "teacher_confidence")
                candidate = {key: row[key] for key in keys if key in row}
                metadata = row.get("generation_metadata", {})
                candidate["generation_metadata"] = {key: metadata[key] for key in
                    ("hit_token_limit", "model", "revision", "seed", "round",
                     "prompt_version", "strategy", "generated_tokens") if key in metadata}
                candidates.append(candidate)
        relative = source.relative_to(root / "artifacts").with_name("candidate_diagnostics.json")
        write(relative, {"schema_version": 1, "candidates": candidates}, source_paths=[source])

    # One evaluation cache per study/dataset; one exact selected input per run.
    # These are enough to retrain students without local teacher/generator weights.
    evaluated, pool_cache = set(), {}
    for run_path in sorted((root / "results").glob("**/k*/seed*/*/run.json")):
        if not (run_path.parent / "metrics.json").exists():
            continue
        run = read(run_path)
        cfg, dataset, seed = run["config"], run["dataset"], run["seed"]
        artifacts = root / cfg["artifacts_dir"]
        scored = artifacts / "scored" / dataset
        source_eval = scored / "evaluation.json"
        study = run_path.relative_to(root / "results").parts[:-5]
        # run path: [study...]/dataset/kN/seedN/condition/run.json
        study_path = Path(*study)
        evaluation_path = Path("replay") / study_path / dataset / "evaluation.json.gz"
        if str(evaluation_path) not in evaluated:
            write(evaluation_path, [compact_record(r) for r in read(source_eval)],
                  source_paths=[source_eval])
            evaluated.add(str(evaluation_path))
        key = (str(artifacts), dataset, seed)
        if key not in pool_cache:
            source_anchors = scored / f"seed{seed}.json"
            source_pool = artifacts / "validated" / dataset / f"seed{seed}" / "eligible_pools.json"
            rows = {r["id"]: r for r in read(source_anchors)}
            if source_pool.exists():
                for pool in read(source_pool)["pools"].values():
                    rows.update({r["id"]: r for r in pool})
            pool_cache[key] = rows, [source_anchors] + ([source_pool] if source_pool.exists() else [])
        rows, input_sources = pool_cache[key]
        training = []
        for record_id in run["training_ids"]:
            row = compact_record(rows[record_id])
            if not cfg.get("require_teacher_flip", True) and "requested_label" in row:
                row["label"] = int(row["requested_label"])
            training.append(row)
        training_path = Path("replay") / run_path.parent.relative_to(root / "results") / "training.json.gz"
        write(training_path, training, source_paths=[run_path, *input_sources])
        source_predictions = run_path.parent / "predictions.npz"
        predictions_path = Path("predictions") / run_path.parent.relative_to(root / "results") / "predictions.npz"
        write(predictions_path, raw=source_predictions.read_bytes(), source_paths=[source_predictions])
        replay_runs.append({"run": str(run_path.parent.relative_to(root)),
                            "training": str(training_path), "evaluation": str(evaluation_path),
                            "predictions": str(predictions_path),
                            "original_signature": run["signature"], "examples": len(training)})
        # Avoid retaining a gigabyte of vectors once each seed has been exported.
        if len(pool_cache) > 2:
            del pool_cache[next(iter(pool_cache))]

    manifest = {"schema_version": 1,
                "purpose": "Portable analysis, qualitative audit, and saved-input student replay",
                "excluded": ["model weights", "optimizer checkpoints", "full source training splits",
                             "hidden representations", "unselected generation prompt bodies"],
                "files": sorted(entries, key=lambda x: x["path"]),
                "source_files": sorted(sources.values(), key=lambda x: x["path"]),
                "replay_runs": replay_runs,
                "total_bytes": sum(e["bytes"] for e in entries)}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Exported {len(entries)} files, {len(replay_runs)} replay inputs, "
          f"{manifest['total_bytes'] / 2**20:.1f} MiB to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    export(args.root, args.output)
