"""Corruption checks for the independent, read-only study auditor."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "verify_global_study", Path(__file__).resolve().parents[2] / "scripts/verify_global_study.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def pending_study(tmp_path):
    root = tmp_path / "results"
    study = {"experiment": "fixture", "generator_configs": {g: g for g in ("q1", "smol", "q3", "phi")},
             "datasets": ["amazon", "cola", "imdb", "sst2", "yelp", "sentiment140"],
             "seeds": list(range(5)), "prompts": {"strategy": "v2", "paper": "paper"},
             "methods": ["global_diverse", "global_boundary"], "strict_generators": ["phi"]}
    rows = [dict(zip(audit.FIELDS, k), status="pending") for k in sorted(audit.planned_keys(study))]
    status = {"experiment": "fixture", "planned": 600, "counts": {"pending": 600}, "runs": rows}
    write(root / "config.json", study)
    write(root / "status.json", status)
    (tmp_path / "code.py").write_text("frozen source\n")
    (root / "source").mkdir()
    (root / "source/code.py").write_text("frozen source\n")
    write(root / "provenance.json", {"source_hashes": {"code.py": audit.file_hash(tmp_path / "code.py")}})
    return root, status


def test_pending_600_grid_requires_explicit_incomplete_mode(tmp_path):
    root, _ = pending_study(tmp_path)
    report = audit.audit(root, allow_incomplete=True, repo=tmp_path)
    assert report["ok"] and not report["complete"] and report["planned"] == 600
    assert report["completed_verified"] == 0
    report = audit.audit(root, repo=tmp_path)
    assert not report["ok"] and "600 cells are not terminal" in report["errors"][0]


def test_incomplete_mode_still_rejects_duplicate_grid_and_failed_cells(tmp_path):
    root, status = pending_study(tmp_path)
    status["runs"][0]["status"] = "failed"
    status["counts"] = {"pending": 599, "failed": 1}
    write(root / "status.json", status)
    report = audit.audit(root, allow_incomplete=True, repo=tmp_path)
    assert not report["ok"] and any("failed status" in e for e in report["errors"])
    status["runs"][0] = copy.deepcopy(status["runs"][1])
    status["counts"] = {"pending": 600}
    write(root / "status.json", status)
    report = audit.audit(root, allow_incomplete=True, repo=tmp_path)
    assert not report["ok"] and "duplicating" in report["errors"][0]


def test_live_source_or_frozen_snapshot_drift_is_detected(tmp_path):
    root, _ = pending_study(tmp_path)
    (tmp_path / "code.py").write_text("changed live source\n")
    (root / "source/code.py").write_text("changed frozen source\n")
    report = audit.audit(root, allow_incomplete=True, repo=tmp_path)
    assert not report["ok"] and any("source changed" in e for e in report["errors"])


def test_pool_attempts_must_match_between_prompts_and_be_contiguous():
    study = {"original_count": 1, "prompts": {"strategy": "v2", "paper": "paper"},
             "generation_candidates": 2, "generation_max_rounds": 2}
    originals = [{"id": "anchor"}]
    pools = {p: {"anchor": [{"anchor_id": "anchor", "generation_metadata": {
        "candidate_index": i, "prompt_version": version}} for i in range(2)]}
             for p, version in study["prompts"].items()}
    frozen = {"pools": pools, "pools_sha256": audit.fingerprint(pools),
              "attempts_per_anchor": {"anchor": 2}, "history": [{"attempts_per_anchor": {"anchor": 2}}]}
    audit.check_pool(frozen, study, originals)
    frozen["pools"]["paper"]["anchor"][1]["generation_metadata"]["candidate_index"] = 2
    frozen["pools_sha256"] = audit.fingerprint(frozen["pools"])
    with pytest.raises(ValueError, match="index gaps"):
        audit.check_pool(frozen, study, originals)


def completed_fixture(tmp_path, *, bad_flip=False, objective=1.0):
    study = {"original_count": 8, "cfe_per_anchor": 3, "budget": 32}
    originals, selected, pools, details = [], [], {}, []
    for a in range(8):
        aid = f"anchor{a}"
        originals.append({"id": aid, "text": f"original {a}", "label": 0,
                          "teacher_prediction": 0, "teacher_logits": [1.0, 0.0], "representation": [0.0] * 24})
        candidates = []
        for i in range(3):
            vector = [0.0] * 24
            vector[3 * a + i] = 1.0
            candidates.append({"id": f"candidate{a}_{i}", "anchor_id": aid, "text": f"candidate {a} {i}",
                               "label": 1, "requested_label": 1, "teacher_prediction": 1,
                               "teacher_logits": [0.0, 1.0], "representation": vector, "valid": True})
        pools[aid] = candidates
        selected.extend(candidates)
        details.append({"anchor_id": aid, "eligible_ids": [r["id"] for r in candidates],
                        "selected_ids": [r["id"] for r in candidates]})
    if bad_flip:
        selected[0].update(label=0, teacher_prediction=0, teacher_logits=[1.0, 0.0])
    training = copy.deepcopy(originals + selected)
    row = {"generator": "phi", "dataset": "amazon", "seed": 0, "prompt": "strategy", "policy": "strict",
           "condition": "global_diverse", "status": "completed", "accuracy": 1.0, "macro_f1": 1.0}
    frozen = {"pools": {"strategy": pools}, "pools_sha256": audit.fingerprint({"strategy": pools}),
              "signature": "frozen signature", "attempts_per_anchor": {a["id"]: 3 for a in originals}}
    selection = {"method": "global_diverse", "require_teacher_flip": True,
                 "selected_ids": [r["id"] for r in selected], "eligible_ids": [r["id"] for r in selected],
                 "selected_count": 24, "per_anchor_quota": 3, "per_anchor": details,
                 "certified_optimal": True, "objective_value": objective,
                 "proof": {"certified_optimal": True, "lexicographic_ties_certified": True,
                           "lower_bound": objective, "upper_bound": objective,
                           "certificate": "only_one_subset_or_no_pairs"}}
    metadata = {k: row[k] for k in audit.FIELDS}
    metadata.update(budget=32, real_count=8, total_count=32, selection=selection,
                    pool_sha256=frozen["pools_sha256"], pool_signature=frozen["signature"],
                    attempts_per_anchor=frozen["attempts_per_anchor"])
    configs = {"strategy": {"train_batch_size": 8, "gradient_accumulation": 1, "epochs": 10}}
    config = dict(configs["strategy"], require_teacher_flip=True)
    evaluation = [{"id": "eval0", "text": "evaluation zero", "label": 0, "teacher_prediction": 0},
                  {"id": "eval1", "text": "evaluation one", "label": 1, "teacher_prediction": 1}]
    signature = audit.fingerprint({"config": audit.fingerprint(config), "records": training,
                                   "evaluation": [("eval0", "evaluation zero", 0, 0),
                                                  ("eval1", "evaluation one", 1, 1)], "metadata": metadata})
    write(tmp_path / "training.json", training)
    write(tmp_path / "selection.json", {"metadata": metadata, "training_sha256": audit.fingerprint(training),
                                        "training_ids": [r["id"] for r in training]})
    write(tmp_path / "run.json", dict(metadata, config=config, signature=signature,
                                      training_ids=[r["id"] for r in training], optimizer_steps=40))
    write(tmp_path / "metrics.json", dict(metadata, status="completed", accuracy=1.0, macro_f1=1.0,
                                          agreement=1.0, n_eval=2, optimizer_steps=40, run_signature=signature))
    np.savez_compressed(tmp_path / "predictions.npz", ids=["eval0", "eval1"], labels=[0, 1],
                        predictions=[0, 1], probabilities=[[0.8, 0.2], [0.1, 0.9]])
    return row, study, frozen, originals, evaluation, configs


def test_completed_run_checks_signatures_and_realized_geometry(tmp_path):
    args = completed_fixture(tmp_path)
    audit.check_completed(tmp_path, *args)
    training = json.loads((tmp_path / "training.json").read_text())
    training[-1]["text"] = "tampered text"
    write(tmp_path / "training.json", training)
    with pytest.raises(ValueError, match="training checksum"):
        audit.check_completed(tmp_path, *args)


def test_strict_nonflip_fails_even_with_consistent_checksums(tmp_path):
    args = completed_fixture(tmp_path, bad_flip=True)
    with pytest.raises(ValueError, match="valid target-class teacher flip"):
        audit.check_completed(tmp_path, *args)


def test_false_objective_certificate_fails_even_with_consistent_signatures(tmp_path):
    args = completed_fixture(tmp_path, objective=0.0)
    with pytest.raises(ValueError, match="realized selection objective"):
        audit.check_completed(tmp_path, *args)


@pytest.mark.parametrize("field,replacement,message", [
    ("ids", ["eval1", "eval0"], "IDs/order"),
    ("labels", [1, 1], "labels differ"),
    ("predictions", [1, 1], "probability argmax"),
    ("probabilities", [[0.8, 0.4], [0.1, 0.9]], "not normalized"),
    ("probabilities", [[np.nan, 0.2], [0.1, 0.9]], "invalid prediction probabilities"),
])
def test_prediction_archive_corruption_is_detected(tmp_path, field, replacement, message):
    args = completed_fixture(tmp_path)
    with np.load(tmp_path / "predictions.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    arrays[field] = np.asarray(replacement)
    np.savez_compressed(tmp_path / "predictions.npz", **arrays)
    with pytest.raises(ValueError, match=message):
        audit.check_completed(tmp_path, *args)


@pytest.mark.parametrize("metric", ["accuracy", "macro_f1", "agreement"])
def test_metric_corruption_is_detected_even_if_status_matches(tmp_path, metric):
    args = completed_fixture(tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    metrics[metric] = 0.5
    write(tmp_path / "metrics.json", metrics)
    if metric in args[0]:
        args[0][metric] = 0.5
    with pytest.raises(ValueError, match=f"{metric} differs from saved predictions"):
        audit.check_completed(tmp_path, *args)


def test_agreement_uses_frozen_teacher_predictions_and_macro_f1_keeps_both_classes(tmp_path):
    evaluation = [{"id": "eval", "label": 0, "teacher_prediction": 1}]
    np.savez_compressed(tmp_path / "predictions.npz", ids=["eval"], labels=[0], predictions=[0],
                        probabilities=[[0.75, 0.25]])
    metrics = {"accuracy": 1.0, "macro_f1": 0.5, "agreement": 0.0, "n_eval": 1}
    audit.check_predictions(tmp_path, evaluation, metrics)
    evaluation[0]["teacher_prediction"] = 0
    with pytest.raises(ValueError, match="agreement differs"):
        audit.check_predictions(tmp_path, evaluation, metrics)
