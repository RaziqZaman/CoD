"""Failure accounting must not double-count selectors or conflate label policies."""
import json
from pathlib import Path

import pytest

from diverse_cod.diagnose_global_failures import diagnose, _fingerprint, _sha


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path, deficient=True, status="infeasible", policy="nominal"):
    root = tmp_path / "results"
    artifacts, sources = tmp_path / "artifacts", tmp_path / "source"
    study = {"experiment": "diagnostic_fixture", "artifacts_dir": str(artifacts),
             "source_root": str(sources), "original_count": 2, "cfe_per_anchor": 2,
             "generation_candidates": 2, "generation_max_rounds": 2}
    write(root / "config.json", study)
    cells = [{"generator": "gen", "prompt": "strategy", "dataset": "data", "policy": policy,
              "seed": 0, "condition": method, "status": status, "error": "recorded failure"}
             for method in ("global_diverse", "global_boundary")]
    write(root / "status.json", {"runs": cells})
    originals = [{"id": f"a{i}", "text": f"original{i}", "teacher_prediction": 0,
                  "label": 0, "representation": [0, 0]} for i in range(2)]
    original_path = sources / "gen/scored/data/seed0.json"
    write(original_path, originals)
    write(root / "gen/data/input_provenance.json", {"files_sha256": {"seed0": _sha(original_path)}})
    pools = {}
    vectors = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    for anchor in originals:
        rows = []
        for i, vector in enumerate(vectors):
            bad = deficient and anchor["id"] == "a0" and i > 0
            rows.append({"id": f"{anchor['id']}_{i}", "text": f"candidate {anchor['id']} {i}",
                         "valid": not bad, "rejection_reason": "duplicate_text" if bad else None,
                         "teacher_prediction": 1, "label": 1, "representation": vector})
        pools[anchor["id"]] = rows
    pool_path = artifacts / "gen/paired_pools/data/seed0/final.json"
    frozen = {"pools": {"strategy": pools}, "attempts_per_anchor": {"a0": 4, "a1": 4},
              "signature": "fixture"}
    frozen["pools_sha256"] = _fingerprint(frozen["pools"])
    write(pool_path, frozen)
    return root, pool_path, original_path


def test_shared_failed_selectors_count_candidates_once_and_explain_duplicates(tmp_path):
    root, pool, originals = fixture(tmp_path)
    before = {path: path.read_bytes() for path in (pool, originals, root / "status.json", root / "config.json")}
    report = diagnose(root)
    assert report["terminal_failed_cells"] == 2 and report["unique_failed_pools"] == 1
    group = report["groups"][0]
    assert group["candidate_count"] == 8  # Not 16 for two failed selectors.
    assert group["deficient_anchor_count"] == 1
    assert group["deficient_rejection_counts"] == {"duplicate_text": 3}
    case = report["cases"][0]
    assert case["deficient_anchor_ids"] == ["a0"]
    assert case["anchors"][0]["eligible_count"] == 1
    assert case["anchors"][0]["attempt_cap_reached"]
    assert case["explanation"] == "insufficient_eligible_candidates"
    assert all(path.read_bytes() == value for path, value in before.items())
    assert (root / "analysis/failure_anchors.csv").exists()


def test_uncertified_optimization_is_separate_from_quota_infeasibility(tmp_path):
    root, _, _ = fixture(tmp_path, deficient=False, status="uncertified")
    report = diagnose(root)
    case = report["cases"][0]
    assert case["deficient_anchor_ids"] == []
    assert case["explanation"] == "optimization_uncertified_with_feasible_candidate_quotas"
    assert case["errors"]["global_diverse"] == "recorded failure"


def test_nominal_teacher_nonflip_is_eligible_but_strict_rejection_is_explained(tmp_path):
    root, pool_path, _ = fixture(tmp_path, deficient=False)
    frozen = json.loads(pool_path.read_text())
    row = frozen["pools"]["strategy"]["a0"][0]
    row.update(valid=False, rejection_reason="teacher_nonflip", teacher_prediction=0)
    frozen["pools_sha256"] = _fingerprint(frozen["pools"])
    write(pool_path, frozen)
    nominal = diagnose(root)["cases"][0]["anchors"][0]
    assert nominal["eligible_count"] == 4 and nominal["rejection_counts"] == {}
    status = json.loads((root / "status.json").read_text())
    for cell in status["runs"]:
        cell["policy"] = "strict"
    write(root / "status.json", status)
    strict = diagnose(root)["cases"][0]["anchors"][0]
    assert strict["eligible_count"] == 3 and strict["rejection_counts"] == {"teacher_nonflip": 1}


def test_changed_frozen_pool_rejected_and_missing_pool_marked_unavailable(tmp_path):
    root, pool_path, _ = fixture(tmp_path)
    frozen = json.loads(pool_path.read_text())
    frozen["pools"]["strategy"]["a0"][0]["text"] = "changed"
    write(pool_path, frozen)
    with pytest.raises(ValueError, match="checksum changed"):
        diagnose(root)
    pool_path.unlink()
    report = diagnose(root)
    assert report["diagnosed_pools"] == 0
    assert report["cases"][0]["diagnostic_status"] == "unavailable"
    assert report["groups"][0]["diagnosed_pools"] == 0
