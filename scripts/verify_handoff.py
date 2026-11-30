#!/usr/bin/env python3
"""Check the prospective Git upload, portable evidence, and optional metrics.

Uses tracked plus nonignored new files, without staging or changing Git history.
Inside a source archive without .git, checks all files in that archive.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote


def candidate_files(root):
    try:
        output = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            stderr=subprocess.DEVNULL)
        return sorted({root / p.decode() for p in output.split(b"\0") if p and (root / p.decode()).is_file()})
    except (subprocess.CalledProcessError, FileNotFoundError):
        return sorted(p for p in root.rglob("*") if p.is_file() and not any(
            part.startswith(".venv") or part in (".git", "__pycache__", ".pytest_cache", ".cache")
            for part in p.relative_to(root).parts))


def check(root, metrics=False):
    files = candidate_files(root)
    candidates = {str(p.relative_to(root)) for p in files}
    errors = []
    max_bytes = 25 * 2**20  # Conservative: also suitable for individual browser uploads.
    for path in files:
        relative = str(path.relative_to(root))
        if path.stat().st_size >= max_bytes:
            errors.append(f"File exceeds project 25 MiB upload ceiling: {relative}")
        if path.suffix in (".pyc", ".safetensors", ".pt") or any(
            part.startswith(".venv") or part in ("artifacts", ".cache", "__pycache__", ".git")
            for part in path.relative_to(root).parts):
            errors.append(f"Cache/weight file in prospective upload: {relative}")
        if path.suffix not in (".md", ".py", ".sh", ".json", ".jsonl", ".txt", ".yml", ".yaml", ".log"):
            continue
        text = path.read_text(errors="replace")
        # Report only filenames, never credential values. This is a heuristic,
        # not a claim to detect every possible secret.
        patterns = (r"\bgh[pousr]_[A-Za-z0-9]{30,}\b", r"\bhf_[A-Za-z0-9]{30,}\b",
                    r"\bAKIA[A-Z0-9]{16}\b", r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
                    r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")
        if any(re.search(pattern, text) for pattern in patterns):
            errors.append(f"Possible credential pattern; inspect locally: {relative}")
        if path.suffix == ".md":
            # Only real Markdown links; backticked example paths need not exist.
            for match in re.finditer(r"\]\(([^\s)]+)(?:\s+\"[^\"]*\")?\)", text):
                target = unquote(match.group(1).strip("<>"))
                if re.match(r"^[a-zA-Z][\w+.-]*:", target) or target.startswith("#"):
                    continue
                target = target.split("#", 1)[0]
                destination = (path.parent / target).resolve()
                try:
                    rel_dest = str(destination.relative_to(root))
                except ValueError:
                    errors.append(f"Nonportable Markdown link in {relative}: {target}")
                    continue
                if not destination.exists():
                    errors.append(f"Missing Markdown link in {relative}: {target}")
                elif destination.is_file() and rel_dest not in candidates:
                    errors.append(f"Markdown link points to ignored file in {relative}: {target}")
                elif destination.is_dir() and not any(p.startswith(rel_dest + "/") for p in candidates):
                    errors.append(f"Markdown link points to unshared directory in {relative}: {target}")

    manifest_path = root / "evidence/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entries = {row["path"]: row for row in manifest["files"]}
    for relative, entry in entries.items():
        path = root / "evidence" / relative
        if "evidence/" + relative not in candidates:
            errors.append(f"Evidence missing from prospective Git upload: {relative}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            errors.append(f"Evidence checksum mismatch: {relative}")
    runs = manifest["replay_runs"]
    actual_runs = {str(p.parent.relative_to(root)) for p in (root / "results").glob("**/k*/seed*/*/metrics.json")}
    if {row["run"] for row in runs} != actual_runs:
        errors.append("Portable replay index does not cover exactly the published metric records")
    original_sources = {row["path"]: row for row in manifest["source_files"]}
    for row in runs:
        source_name = row["run"] + "/run.json"
        source = root / source_name
        if hashlib.sha256(source.read_bytes()).hexdigest() != original_sources[source_name]["sha256"]:
            errors.append(f"Published run changed since evidence export: {source_name}")
        training = json.loads(gzip.decompress((root / "evidence" / row["training"]).read_bytes()))
        run = json.loads(source.read_text())
        if [r["id"] for r in training] != run["training_ids"] or len(training) != run["total_count"]:
            errors.append(f"Training IDs/budget mismatch: {source_name}")

    verified_metrics = 0
    if metrics:
        import numpy as np
        sys.path.insert(0, str(root))
        from diverse_cod.evaluate import classification_metrics
        evaluations = {}
        for row in runs:
            key = row["evaluation"]
            if key not in evaluations:
                evaluations[key] = json.loads(gzip.decompress((root / "evidence" / key).read_bytes()))
            evaluation = evaluations[key]
            with np.load(root / "evidence" / row["predictions"], allow_pickle=False) as prediction:
                if prediction["ids"].tolist() != [r["id"] for r in evaluation]:
                    errors.append(f"Evaluation ID mismatch: {row['run']}")
                    continue
                if prediction["labels"].tolist() != [r["label"] for r in evaluation]:
                    errors.append(f"Evaluation label mismatch: {row['run']}")
                    continue
                observed = classification_metrics(prediction["labels"].tolist(), prediction["predictions"].tolist(),
                                                   [r["teacher_prediction"] for r in evaluation])
            saved = json.loads((root / row["run"] / "metrics.json").read_text())
            for key, value in observed.items():
                if not np.isclose(value, saved[key], rtol=0, atol=1e-12):
                    errors.append(f"Recomputed {key} differs: {row['run']}")
            verified_metrics += 1
    largest = max(files, key=lambda p: p.stat().st_size)
    return {"status": "passed" if not errors else "failed", "errors": errors,
            "upload_files": len(files), "upload_bytes": sum(p.stat().st_size for p in files),
            "largest_file": str(largest.relative_to(root)), "largest_file_bytes": largest.stat().st_size,
            "evidence_files_verified": len(entries), "replay_inputs_verified": len(runs),
            "metric_records_recomputed": verified_metrics,
            "scope": "Working-tree upload candidates, relative Markdown links, evidence checksums, input IDs/budgets; optional saved-prediction metric recomputation",
            "secret_check": "Common credential patterns only; no values printed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--metrics", action="store_true", help="Also recompute all metrics (requires NumPy)")
    parser.add_argument("--json", type=Path, help="Optional machine-readable check report")
    args = parser.parse_args()
    result = check(args.root.resolve(), args.metrics)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 1)
