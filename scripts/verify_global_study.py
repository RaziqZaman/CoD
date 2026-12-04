#!/usr/bin/env python3
"""Read-only integrity audit of a global-selection study status snapshot.

Does not regenerate candidates, run optimization, train, or rewrite artifacts.
Proof metadata and realized objectives are checked; MILP proofs are not rerun.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


FIELDS = ("generator", "dataset", "seed", "prompt", "policy", "condition")
TERMINAL = {"completed", "infeasible", "uncertified"}
INCOMPLETE = {"pending", "running", "selected"}


def read(path):
    return json.loads(Path(path).read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(text):
    return " ".join(text.casefold().split())


def key(row):
    return tuple(row[field] for field in FIELDS)


def planned_keys(study):
    return {
        (generator, dataset, seed, prompt, policy, method)
        for generator in study["generator_configs"]
        for dataset, seed, prompt, method in itertools.product(
            study["datasets"], study["seeds"], study["prompts"], study["methods"])
        for policy in (["nominal", "strict"] if generator in study["strict_generators"] else ["nominal"])
    }


def run_dir(root, row):
    return (root / row["generator"] / row["prompt"] / row["policy"] / row["dataset"] /
            "k32" / f"seed{row['seed']}" / row["condition"])


def check_pool(frozen, study, originals):
    anchors = originals[:study["original_count"]]
    ids = {str(row["id"]) for row in anchors}
    attempts = frozen["attempts_per_anchor"]
    require(set(attempts) == ids, "attempt counts do not cover exactly the selected originals")
    require(set(frozen["pools"]) == set(study["prompts"]), "frozen prompt pools differ from study")
    require(fingerprint(frozen["pools"]) == frozen["pools_sha256"], "frozen pool checksum mismatch")
    maximum = study["generation_candidates"] * study["generation_max_rounds"]
    for count in attempts.values():
        require(isinstance(count, int) and 0 < count <= maximum
                and count % study["generation_candidates"] == 0, "invalid candidate attempt count")
    for prompt, pools in frozen["pools"].items():
        require(set(pools) == ids, f"{prompt}: pool anchors differ")
        for aid, rows in pools.items():
            require(len(rows) == attempts[aid], f"{prompt}/{aid}: unmatched attempts across prompts")
            indices = [r["generation_metadata"]["candidate_index"] for r in rows]
            require(sorted(indices) == list(range(attempts[aid])), f"{prompt}/{aid}: candidate index gaps")
            require(all(str(r["anchor_id"]) == aid for r in rows), f"{prompt}/{aid}: wrong candidate owner")
            require(all(r["generation_metadata"]["prompt_version"] == study["prompts"][prompt]
                        for r in rows), f"{prompt}: wrong candidate prompt version")
    require(frozen["history"][-1]["attempts_per_anchor"] == attempts, "history/final attempts differ")


def check_predictions(path, evaluation, metrics):
    """Independently recompute binary metrics from saved predictions and frozen inputs."""
    count = len(evaluation)
    require(count > 0, "empty evaluation input")
    expected_ids = np.asarray([row["id"] for row in evaluation])
    expected_labels = np.asarray([row["label"] for row in evaluation])
    teacher = np.asarray([row["teacher_prediction"] for row in evaluation])
    require(np.isin(expected_labels, [0, 1]).all() and np.isin(teacher, [0, 1]).all(),
            "frozen evaluation is not binary")
    with np.load(path / "predictions.npz", allow_pickle=False) as arrays:
        require(set(arrays.files) == {"ids", "labels", "predictions", "probabilities"},
                "prediction archive fields differ from the saved format")
        ids, labels, predictions, probabilities = (arrays[name] for name in
                                                    ("ids", "labels", "predictions", "probabilities"))
    require(ids.shape == (count,) and np.array_equal(ids, expected_ids),
            "prediction IDs/order differ from frozen evaluation")
    require(labels.shape == (count,) and labels.dtype.kind in "iu"
            and np.array_equal(labels, expected_labels), "prediction labels differ from frozen evaluation")
    require(predictions.shape == (count,) and predictions.dtype.kind in "iu"
            and np.isin(predictions, [0, 1]).all(), "invalid saved binary predictions")
    require(probabilities.shape == (count, 2) and np.isfinite(probabilities).all()
            and (probabilities >= 0).all() and (probabilities <= 1).all(), "invalid prediction probabilities")
    require(np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6),
            "prediction probabilities are not normalized")
    require(np.array_equal(probabilities.argmax(axis=1), predictions),
            "saved predictions disagree with probability argmax")
    f1 = []
    for label in (0, 1):
        tp = int(np.count_nonzero((labels == label) & (predictions == label)))
        fp = int(np.count_nonzero((labels != label) & (predictions == label)))
        fn = int(np.count_nonzero((labels == label) & (predictions != label)))
        denominator = 2 * tp + fp + fn
        f1.append(2 * tp / denominator if denominator else 0.0)
    recomputed = {"accuracy": int(np.count_nonzero(labels == predictions)) / count,
                  "macro_f1": sum(f1) / 2,
                  "agreement": int(np.count_nonzero(predictions == teacher)) / count}
    for name, value in recomputed.items():
        require(math.isclose(metrics[name], value, rel_tol=0, abs_tol=1e-12),
                f"{name} differs from saved predictions and frozen evaluation")
    require(metrics["n_eval"] == count, "prediction/evaluation count differs")


def check_completed(path, row, study, frozen, originals, evaluation, configs):
    training = read(path / "training.json")
    saved = read(path / "selection.json")
    metadata = saved["metadata"]
    selection = metadata["selection"]
    metrics = read(path / "metrics.json")
    run = read(path / "run.json")
    original_count, quota, budget = (study[x] for x in ("original_count", "cfe_per_anchor", "budget"))
    anchors, selected = training[:original_count], training[original_count:]
    require(original_count == 8 and quota == 3 and budget == 32, "expected the declared 8+24 study budget")
    require(training[:original_count] == originals[:original_count], "original examples changed")
    require(len(training) == budget and len(selected) == original_count * quota, "training budget mismatch")
    require(len({r["id"] for r in training}) == budget, "duplicate training IDs")
    require(len({normalized(r["text"]) for r in training}) == budget, "duplicate training text")
    require(fingerprint(training) == saved["training_sha256"], "training checksum mismatch")
    require(saved["training_ids"] == run["training_ids"] == [r["id"] for r in training], "training ID order mismatch")
    for field in FIELDS:
        require(metadata[field] == row[field] == metrics[field] == run[field], f"{field}: cell identity mismatch")
    for name, value in metadata.items():
        require(run.get(name) == value and metrics.get(name) == value, f"{name}: saved metadata mismatch")
    require(metrics["status"] == "completed", "metrics not marked completed")
    for name in ("accuracy", "macro_f1", "agreement"):
        value = metrics[name]
        require(isinstance(value, (float, int)) and math.isfinite(value) and 0 <= value <= 1,
                f"invalid {name}")
    require(row["accuracy"] == metrics["accuracy"] and row["macro_f1"] == metrics["macro_f1"],
            "status/metrics differ")
    require(metrics["n_eval"] == len(evaluation), "evaluation count differs")
    check_predictions(path, evaluation, metrics)
    require(metadata["real_count"] == original_count and metadata["total_count"] == budget
            and metadata["budget"] == budget, "metadata budget mismatch")
    require(metadata["pool_sha256"] == frozen["pools_sha256"]
            and metadata["pool_signature"] == frozen["signature"], "selection uses a different frozen pool")
    require(metadata["attempts_per_anchor"] == frozen["attempts_per_anchor"], "selection attempt counts differ")
    strict = row["policy"] == "strict"
    expected_config = dict(configs[row["prompt"]], require_teacher_flip=strict)
    require(run["config"] == expected_config, "run/resolved configuration mismatch")
    config = run["config"]
    operational = {"results_dir", "artifacts_dir", "datasets", "budgets", "seeds", "generation_max_rounds"}
    config_hash = fingerprint({k: v for k, v in config.items() if k not in operational})
    signature = fingerprint({"config": config_hash, "records": training,
                             "evaluation": [(r["id"], r["text"], r["label"], r["teacher_prediction"])
                                            for r in evaluation], "metadata": metadata})
    require(signature == run["signature"] == metrics["run_signature"], "distillation signature mismatch")
    expected_steps = math.ceil(budget / (config["train_batch_size"] * config["gradient_accumulation"])) * config["epochs"]
    require(metrics["optimizer_steps"] == run["optimizer_steps"] == expected_steps, "optimizer-step budget mismatch")
    anchor_map = {str(r["id"]): r for r in anchors}
    require(Counter(str(r["anchor_id"]) for r in selected) == Counter({a: quota for a in anchor_map}),
            "counterfactual per-original quota mismatch")
    require(selection["selected_ids"] == [r["id"] for r in selected], "selected ID order mismatch")
    require(selection["method"] == row["condition"] and selection["require_teacher_flip"] == strict,
            "selection method/policy mismatch")
    require(selection["selected_count"] == len(selected) and selection["per_anchor_quota"] == quota,
            "selection count mismatch")
    raw_lookup = {str(r["id"]): r for rows in frozen["pools"][row["prompt"]].values() for r in rows}
    require(set(selection["selected_ids"]) <= set(selection["eligible_ids"]), "selected IDs outside eligible pool")
    for candidate in selected:
        raw = raw_lookup[str(candidate["id"])]
        expected = dict(raw, label=int(raw["teacher_prediction"] if strict else raw["requested_label"]))
        require(candidate == expected, "selected record changed from frozen candidate")
        if strict:
            require(candidate["valid"] is True and candidate["teacher_prediction"] == candidate["requested_label"]
                    and candidate["teacher_prediction"] != anchor_map[str(candidate["anchor_id"])]["teacher_prediction"],
                    "strict candidate does not make a valid target-class teacher flip")
        else:
            require(candidate.get("valid") is not False or candidate.get("rejection_reason") in {
                "teacher_nonflip", "wrong_target_class"}, "nominal candidate fails eligibility")
    for record in training:
        logits = np.asarray(record["teacher_logits"], dtype=float)
        require(logits.ndim == 1 and len(logits) == 2 and np.isfinite(logits).all(), "invalid binary teacher logits")
        require(int(logits.argmax()) == record["teacher_prediction"] and record["label"] in (0, 1),
                "invalid teacher prediction or training label")
    proof = selection["proof"]
    require(selection["certified_optimal"] is True and proof["certified_optimal"] is True
            and proof["lexicographic_ties_certified"] is True, "selection lacks optimal/canonical certificate")
    require(proof["lower_bound"] == proof["upper_bound"] == selection["objective_value"], "certified bounds differ")
    if row["condition"] == "global_boundary":
        score = sum(abs(r["teacher_logits"][0] - r["teacher_logits"][1]) for r in selected)
        require(proof["certificate"] == "additive_objective_separable_under_per_anchor_quotas",
                "unexpected boundary certificate")
        for detail in selection["per_anchor"]:
            ranked = sorted((raw_lookup[str(i)] for i in detail["eligible_ids"]),
                            key=lambda r: (abs(r["teacher_logits"][0] - r["teacher_logits"][1]), str(r["id"])))
            require(set(detail["selected_ids"]) == {r["id"] for r in ranked[:quota]},
                    "boundary selection is not the canonical minimum-margin subset")
    else:
        vectors = np.asarray([np.asarray(r["representation"]) - np.asarray(
            anchor_map[str(r["anchor_id"])]["representation"]) for r in selected])
        lengths = np.linalg.norm(vectors, axis=1)
        require(np.isfinite(vectors).all() and (lengths > 0).all(), "invalid selected directions")
        vectors = vectors / lengths[:, None]
        distances = np.clip(1 - vectors @ vectors.T, 0, 2)
        score = float(distances[np.triu_indices(len(selected), 1)].min())
        require(proof["certificate"] in {"adjacent_finite_distance_thresholds", "only_one_subset_or_no_pairs"},
                "unexpected diversity certificate")
    require(math.isclose(score, selection["objective_value"], rel_tol=1e-10, abs_tol=1e-12),
            "realized selection objective differs from certificate")
    return selection


def audit(root, allow_incomplete=False, repo=None):
    root = Path(root).resolve()
    repo = Path(repo or Path(__file__).resolve().parents[1]).resolve()
    errors, verified, frozen_count, input_count = [], 0, 0, 0
    def attempt(label, action):
        try:
            return action()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            errors.append(f"{label}: {exc}")
            return None
    try:
        study, status, provenance = (read(root / name) for name in ("config.json", "status.json", "provenance.json"))
        expected = planned_keys(study)
        rows = status["runs"]
        counts = dict(Counter(r["status"] for r in rows))
        require(len(rows) == len(expected) == status["planned"], "planned/status grid count mismatch")
        require(len({key(r) for r in rows}) == len(rows) and {key(r) for r in rows} == expected,
                "status grid is missing, duplicating, or adding cells")
        require(counts == status["counts"], "status counts do not match rows")
        require(status["experiment"] == study["experiment"], "experiment identity mismatch")
        require(isinstance(provenance.get("source_hashes"), dict) and provenance["source_hashes"],
                "missing source hash inventory")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"ok": False, "root": str(root), "errors": [f"study grid: {exc}"]}
    for relative, digest in provenance["source_hashes"].items():
        def source_check(relative=relative, digest=digest):
            require(file_hash(repo / relative) == digest, "live source changed")
            require(file_hash(root / "source" / relative) == digest, "frozen source snapshot changed")
        attempt(f"source {relative}", source_check)
    require_policy = lambda g: "strict" if g in study["strict_generators"] else "nominal"
    groups = defaultdict(list)
    nonterminal = sum(r["status"] not in TERMINAL for r in rows)
    if not allow_incomplete and nonterminal:
        errors.append(f"study is incomplete: {nonterminal} cells are not terminal; use --allow-incomplete during execution")
    for row in rows:
        state = row["status"]
        if state not in TERMINAL | INCOMPLETE:
            errors.append(f"{key(row)}: unexpected or failed status {state}")
        groups[(row["generator"], row["dataset"])].append(row)
    for (generator, dataset), dataset_rows in groups.items():
        provenance_path = root / generator / dataset / "input_provenance.json"
        active = any(r["status"] in TERMINAL for r in dataset_rows)
        if not provenance_path.exists() and not active:
            continue
        def inputs():
            record = read(provenance_path)
            source = repo / record["source_root"]
            mapping = {"splits": source / "data" / dataset / "splits.json",
                       "manifest": source / "data" / dataset / "manifest.json",
                       "evaluation": source / "scored" / dataset / "evaluation.json"}
            mapping.update({f"seed{s}": source / "scored" / dataset / f"seed{s}.json" for s in study["seeds"]})
            require(set(mapping) == set(record["files_sha256"]), "input hash inventory differs")
            for name, path in mapping.items():
                require(file_hash(path) == record["files_sha256"][name], f"historical {name} changed")
            return source, read(mapping["evaluation"]), read(root / generator / dataset / "resolved_configs.json")
        loaded = attempt(f"inputs {generator}/{dataset}", inputs)
        if loaded is None:
            continue
        input_count += 1
        source, evaluation, configs = loaded
        for seed in study["seeds"]:
            seed_rows = [r for r in dataset_rows if r["seed"] == seed]
            pool_path = (repo / study["artifacts_dir"] / generator / "paired_pools" /
                         dataset / f"seed{seed}" / "final.json")
            if not pool_path.exists() and not any(r["status"] in TERMINAL for r in seed_rows):
                continue
            def frozen_inputs():
                frozen = read(pool_path)
                originals = read(source / "scored" / dataset / f"seed{seed}.json")
                check_pool(frozen, study, originals)
                require(frozen["required_policy"] == require_policy(generator), "wrong shared-pool retry policy")
                return frozen, originals
            loaded_pool = attempt(f"pool {generator}/{dataset}/{seed}", frozen_inputs)
            if loaded_pool is None:
                continue
            frozen_count += 1
            frozen, originals = loaded_pool
            paired = {}
            for row in seed_rows:
                path = run_dir(root, row)
                if row["status"] == "completed":
                    selection = attempt(str(path.relative_to(root)), lambda row=row, path=path:
                                        check_completed(path, row, study, frozen, originals, evaluation, configs))
                    if selection is not None:
                        verified += 1
                        pair_key = (row["prompt"], row["policy"])
                        identity = (selection["pool_sha256"], selection["eligible_ids"])
                        if pair_key in paired and paired[pair_key] != identity:
                            errors.append(f"{generator}/{dataset}/{seed}/{pair_key}: selectors used different eligible pools")
                        paired[pair_key] = identity
                elif row["status"] in {"infeasible", "uncertified"}:
                    def failure_check(row=row, path=path):
                        failure = read(path / "failure.json")
                        require(key(failure) == key(row) and failure["status"] == row["status"], "failure/status mismatch")
                        require(bool(failure["error"]) and not (path / "metrics.json").exists(), "failure has metrics or no reason")
                        if row["status"] == "infeasible":
                            counts = frozen["history"][-1]["eligibility"][row["prompt"]][row["policy"]]
                            require(any(v < study["cfe_per_anchor"] for v in counts.values()), "infeasibility lacks a missing quota")
                        else:
                            proof = failure["selection_audit"]
                            require(isinstance(proof, dict) and not (
                                proof.get("certified_optimal") and proof.get("lexicographic_ties_certified")),
                                "uncertified outcome contains a complete certificate")
                    attempt(str(path.relative_to(root)), failure_check)
    return {"ok": not errors, "root": str(root), "experiment": study["experiment"],
            "planned": len(expected), "status_snapshot_updated_at": status.get("updated_at"),
            "status_counts": counts, "complete": all(r["status"] in TERMINAL for r in rows),
            "completed_verified": verified, "frozen_pool_groups_verified": frozen_count,
            "input_groups_verified": input_count, "allow_incomplete": bool(allow_incomplete),
            "prediction_metrics_recomputed": verified,
            "proof_scope": "saved proof metadata and realized objectives checked; MILP is not rerun",
            "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/global_selection_20261204"))
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--output", type=Path, help="Write a separate JSON report only when requested")
    args = parser.parse_args()
    report = audit(args.root, args.allow_incomplete)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
