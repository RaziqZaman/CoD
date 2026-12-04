"""Read-only explanations of terminal failures in the frozen global study.

Only this command's small JSON/CSV reports are written. Candidate pools, retry
caps, selections, status files, and the experiment runner are never modified.
Two failed selectors sharing a pool contribute candidate counts only once.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from .select import _pool


GROUP_FIELDS = ("generator", "prompt", "dataset", "policy")
POOL_FIELDS = GROUP_FIELDS + ("seed",)
TERMINAL_FAILURES = {"infeasible", "uncertified"}
DEFAULT_ROOT = "results/global_selection_20261204"


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _resolve(root, value):
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    candidate = root.resolve().parent.parent / path
    return candidate if candidate.exists() else path


def _rejection_breakdown(rows, selector_rejections, strict):
    """Expand the selector's generic validation failure using frozen reasons."""
    reasons = Counter(selector_rejections)
    generic = reasons.pop("validation_failure", 0)
    upstream = Counter()
    for row in rows:
        nominal_exception = (not strict and row.get("rejection_reason") in
                             {"teacher_nonflip", "wrong_target_class"})
        if row.get("valid") is False and not nominal_exception:
            upstream[row.get("rejection_reason") or "validation_failure_unspecified"] += 1
    if sum(upstream.values()) != generic:
        raise ValueError("Frozen rejection accounting disagrees with shared eligibility")
    reasons.update(upstream)
    return dict(sorted(reasons.items()))


def _inspect(root, study, key, failures, cache):
    identity = dict(zip(POOL_FIELDS, key))
    generator, prompt, dataset, policy, seed = key
    record = dict(identity,
                  failed_cells=len(failures),
                  failed_conditions=sorted(row["condition"] for row in failures),
                  terminal_status_counts=dict(sorted(Counter(row["status"] for row in failures).items())),
                  errors={row["condition"]: row.get("error") for row in failures},
                  quota_per_anchor=study["cfe_per_anchor"],
                  attempt_cap_per_anchor=study["generation_candidates"] * study["generation_max_rounds"],
                  anchors=[], deficient_anchor_ids=[])
    frozen_path = (_resolve(root, study["artifacts_dir"]) / generator / "paired_pools"
                   / dataset / f"seed{seed}" / "final.json")
    anchor_path = (_resolve(root, study["source_root"]) / generator / "scored"
                   / dataset / f"seed{seed}.json")
    record.update(frozen_pool_path=str(frozen_path), original_source_path=str(anchor_path))
    if not frozen_path.exists() or not anchor_path.exists():
        record.update(diagnostic_status="unavailable", reason="Frozen pool or original source file is missing")
        return record
    source_key = (generator, dataset, seed)
    if source_key not in cache:
        frozen = _read(frozen_path)
        if frozen.get("pools_sha256") != _fingerprint(frozen["pools"]):
            raise ValueError(f"Frozen candidate pool checksum changed: {frozen_path}")
        provenance_path = root / generator / dataset / "input_provenance.json"
        source_verified = False
        if provenance_path.exists():
            expected = _read(provenance_path).get("files_sha256", {}).get(f"seed{seed}")
            if expected is None or expected != _sha(anchor_path):
                raise ValueError(f"Original-anchor provenance mismatch: {anchor_path}")
            source_verified = True
        originals = _read(anchor_path)[:study["original_count"]]
        if len(originals) != study["original_count"]:
            raise ValueError("Insufficient original anchors in saved source")
        cache[source_key] = (frozen, originals, source_verified)
    frozen, originals, source_verified = cache[source_key]
    record.update(pool_sha256=frozen["pools_sha256"], pool_signature=frozen.get("signature"),
                  pool_checksum_verified=True, original_source_checksum_verified=source_verified)
    prompt_pool = frozen["pools"][prompt]
    strict = policy == "strict"
    rejection_counts, candidate_total, eligible_total = Counter(), 0, 0
    for anchor in originals:
        aid = str(anchor["id"])
        candidates = prompt_pool.get(aid, [])
        attempts = frozen["attempts_per_anchor"].get(aid)
        if attempts != len(candidates):
            raise ValueError(f"Frozen attempt count disagrees with candidate count: {aid}")
        eligible, _, rejected = _pool(anchor, candidates, require_teacher_flip=strict)
        detailed = _rejection_breakdown(candidates, rejected, strict)
        if sum(detailed.values()) != len(candidates) - len(eligible):
            raise ValueError(f"Candidate rejection totals do not reconcile: {aid}")
        deficient = len(eligible) < study["cfe_per_anchor"]
        anchor_row = dict(identity, anchor_id=aid, candidate_count=len(candidates),
                          eligible_count=len(eligible), rejected_count=len(candidates) - len(eligible),
                          required=study["cfe_per_anchor"], deficient=deficient,
                          shortfall=max(0, study["cfe_per_anchor"] - len(eligible)),
                          attempt_cap_reached=attempts == record["attempt_cap_per_anchor"],
                          rejection_counts=detailed, selector_rejection_counts=rejected,
                          stored_rejection_counts=dict(sorted(Counter(
                              row.get("rejection_reason") or "none" for row in candidates).items())))
        record["anchors"].append(anchor_row)
        if deficient:
            record["deficient_anchor_ids"].append(aid)
        rejection_counts.update(detailed)
        candidate_total += len(candidates)
        eligible_total += len(eligible)
    if record["deficient_anchor_ids"]:
        explanation = "insufficient_eligible_candidates"
    elif any(row["status"] == "infeasible" for row in failures):
        explanation = "infeasible_status_not_explained_by_replayed_quota"
    else:
        explanation = "optimization_uncertified_with_feasible_candidate_quotas"
    record.update(diagnostic_status="available", explanation=explanation,
                  candidate_count=candidate_total, eligible_count=eligible_total,
                  rejection_counts=dict(sorted(rejection_counts.items())))
    return record


def _groups(cases):
    grouped = defaultdict(list)
    for case in cases:
        grouped[tuple(case[name] for name in GROUP_FIELDS)].append(case)
    rows = []
    for group in sorted(grouped):
        values = grouped[group]
        available = [case for case in values if case["diagnostic_status"] == "available"]
        counts, deficient_counts, statuses = Counter(), Counter(), Counter()
        deficient = []
        for case in values:
            statuses.update(case["terminal_status_counts"])
        for case in available:
            counts.update(case["rejection_counts"])
            for anchor in case["anchors"]:
                if anchor["deficient"]:
                    deficient_counts.update(anchor["rejection_counts"])
                    deficient.append({key: anchor[key] for key in
                                      ("seed", "anchor_id", "candidate_count", "eligible_count", "required", "shortfall")})
        rows.append(dict(zip(GROUP_FIELDS, group), unique_failed_pools=len(values),
                         diagnosed_pools=len(available), failed_cells=sum(case["failed_cells"] for case in values),
                         seeds=sorted(case["seed"] for case in values),
                         terminal_status_counts=dict(sorted(statuses.items())),
                         candidate_count=sum(case["candidate_count"] for case in available),
                         eligible_count=sum(case["eligible_count"] for case in available),
                         rejection_counts=dict(sorted(counts.items())),
                         deficient_anchor_count=len(deficient), deficient_anchors=deficient,
                         deficient_rejection_counts=dict(sorted(deficient_counts.items()))))
    return rows


def _csv(path, rows, empty_fields):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or empty_fields
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def diagnose(root=DEFAULT_ROOT, output=None):
    root = Path(root)
    study = _read(root / "config.json")
    snapshot = _read(root / "status.json")
    provenance_path = root / "provenance.json"
    if provenance_path.exists():
        expected = _read(provenance_path).get("source_hashes", {})
        for filename in ("select.py", "data.py"):
            key = f"diverse_cod/{filename}"
            if key in expected and _sha(Path(__file__).with_name(filename)) != expected[key]:
                raise ValueError(f"Current eligibility source differs from frozen experiment: {key}")
    terminal = [row for row in snapshot["runs"] if row["status"] in TERMINAL_FAILURES]
    grouped = defaultdict(list)
    seen = set()
    for row in terminal:
        key = tuple(row[name] for name in POOL_FIELDS)
        cell = key + (row["condition"],)
        if cell in seen:
            raise ValueError("Duplicate terminal cell in status snapshot")
        seen.add(cell)
        grouped[key].append(row)
    cache = {}
    cases = [_inspect(root, study, key, grouped[key], cache) for key in sorted(grouped)]
    report = {"schema_version": 1, "source_root": str(root), "experiment": study["experiment"],
              "status_snapshot_updated_at": snapshot.get("updated_at"),
              "terminal_failed_cells": len(terminal), "unique_failed_pools": len(cases),
              "diagnosed_pools": sum(case["diagnostic_status"] == "available" for case in cases),
              "terminal_status_counts": dict(sorted(Counter(row["status"] for row in terminal).items())),
              "counting_unit": "Candidate counts occur once per generator/prompt/dataset/policy/seed, regardless of how many selectors failed.",
              "limitations": ["Diagnostics replay shared eligibility on frozen pools; no generation, training, or optimization is rerun.",
                              "Uncertified solver errors are reported verbatim; no unsaved solver proof is reconstructed.",
                              "Missing working artifacts are marked unavailable, not inferred from error strings."],
              "cases": cases, "groups": _groups(cases)}
    output = Path(output) if output is not None else root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    (output / "failure_diagnostics.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _csv(output / "failure_cases.csv", [{key: value for key, value in case.items() if key != "anchors"}
                                        for case in cases], list(POOL_FIELDS) + ["diagnostic_status"])
    _csv(output / "failure_anchors.csv", [anchor for case in cases for anchor in case["anchors"]],
         list(POOL_FIELDS) + ["anchor_id", "eligible_count", "deficient"])
    _csv(output / "failure_groups.csv", report["groups"], list(GROUP_FIELDS) + ["unique_failed_pools"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = diagnose(args.root, args.output)
    print(json.dumps({key: report[key] for key in
                      ("terminal_failed_cells", "unique_failed_pools", "diagnosed_pools", "terminal_status_counts")}))


if __name__ == "__main__":
    main()
