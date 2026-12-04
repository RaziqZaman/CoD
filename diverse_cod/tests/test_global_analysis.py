"""Analysis tests use synthetic metrics, never experimental accuracy claims."""
import copy
import csv
import json
from pathlib import Path

import pytest

from diverse_cod.analyze_global_study import analyze, planned_cells, _metric_path


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def study_fixture(tmp_path, seeds=(0, 1, 2, 3, 4)):
    study = {"experiment": "fixture", "generator_configs": {"phi35_mini": "unused"},
             "datasets": ["dataset"], "seeds": list(seeds),
             "prompts": {"strategy": "v1", "paper": "paper"},
             "methods": ["global_diverse", "global_boundary"],
             "strict_generators": ["phi35_mini"], "original_count": 8, "budget": 32,
             "artifacts_dir": str(tmp_path / "artifacts")}
    write(tmp_path / "config.json", study)
    states = []
    for cell in planned_cells(study):
        value = 0.4 + 0.01 * cell["seed"]
        value += 0.1 if cell["condition"] == "global_diverse" else 0
        value += 0.02 if cell["prompt"] == "paper" else 0
        value += 0.03 if cell["policy"] == "strict" else 0
        record = dict(cell, budget=32, real_count=8, total_count=32,
                      accuracy=value, macro_f1=value - 0.1, status="completed",
                      pool_sha256=f"joint-pool-{cell['seed']}", pool_signature=f"signature-{cell['seed']}",
                      attempts_per_anchor={f"a{i}": 16 for i in range(8)},
                      train_seconds=3.0, eval_seconds=0.2,
                      selection={"method": cell["condition"], "certified_optimal": True,
                                 "require_teacher_flip": cell["policy"] == "strict",
                                 "pool_sha256": f"eligible-{cell['seed']}-{cell['prompt']}-{cell['policy']}",
                                 "proof": {"lexicographic_ties_certified": True},
                                 "per_anchor": [{"anchor_id": f"a{i}"} for i in range(8)]})
        write(_metric_path(tmp_path, cell, 32), record)
        states.append(dict(cell, status="completed"))
    write(tmp_path / "status.json", {"planned": len(states), "runs": states})
    return study, states


def test_config_defines_full600_grid():
    config = json.loads(Path("diverse_cod/config/global_selection_600.json").read_text())
    rows = planned_cells(config)
    assert len(rows) == 600
    assert sum(row["policy"] == "strict" for row in rows) == 120


def test_all_three_contrast_families_pair_seeds_and_allow_policy_pool_changes(tmp_path):
    study, _ = study_fixture(tmp_path)
    result = analyze(tmp_path, figures=False)
    assert result["planned"] == result["completed"] == 40
    assert result["summary_groups"] == 8
    assert result["paired_comparison_groups"] == 12
    effects = {"diverse_minus_boundary": 0.1, "paper_minus_strategy": 0.02,
               "strict_minus_nominal": 0.03}
    for row in result["paired_comparisons"]:
        assert row["n"] == 5 and row["paired_seeds"] == [0, 1, 2, 3, 4]
        assert row["accuracy_mean"] == pytest.approx(effects[row["contrast"]])
        assert row["macro_f1_mean_pp"] == pytest.approx(100 * effects[row["contrast"]])
        assert row["accuracy_ci95_low"] is not None
        assert row["pairing_validation"] == "verified"
    assert len(list(csv.DictReader((tmp_path / "analysis/run_metrics.csv").open()))) == 40
    assert (tmp_path / "analysis/summary.csv").exists()


def test_missing_infeasible_and_uncertified_are_retained_without_imputation(tmp_path):
    study, states = study_fixture(tmp_path)
    targets = [(states[0], "infeasible"), (states[8], "uncertified"), (states[16], "pending")]
    for row, status in targets:
        row["status"] = status
        _metric_path(tmp_path, row, 32).unlink()
    write(tmp_path / "status.json", {"planned": len(states), "runs": states})
    result = analyze(tmp_path, figures=False)
    assert result["planned"] == 40 and result["completed"] == 37
    affected = [r for r in result["paired_comparisons"] if r["n"] < 5]
    assert affected and all(r["accuracy_ci95_low"] is None for r in affected)
    assert any(r["infeasible_pair_seeds"] == [0] for r in affected)
    assert any(r["uncertified_pair_seeds"] == [1] for r in affected)
    assert result["status_counts"]["pending"] == 1


def test_metrics_require_explicit_completion_and_tracker_completion(tmp_path):
    study, states = study_fixture(tmp_path, seeds=(0,))
    path = _metric_path(tmp_path, states[0], 32)
    record = json.loads(path.read_text())
    del record["status"]
    write(path, record)
    states[1]["status"] = "running"
    write(tmp_path / "status.json", {"planned": len(states), "runs": states})
    result = analyze(tmp_path, figures=False)
    assert result["completed"] == 6
    assert result["status_counts"]["incomplete_metrics"] == 1
    assert result["status_counts"]["running"] == 1
    assert len(result["warnings"]) == 2


@pytest.mark.parametrize("field", ["pool_sha256", "eligible_pool", "attempts"])
def test_pair_provenance_mismatch_rejected_before_outputs(tmp_path, field):
    study, states = study_fixture(tmp_path, seeds=(0,))
    path = _metric_path(tmp_path, states[0], 32)
    record = json.loads(path.read_text())
    if field == "pool_sha256":
        record[field] = "different-paired-pool"
    elif field == "eligible_pool":
        record["selection"]["pool_sha256"] = "different-eligible-pool"
    else:
        record["attempts_per_anchor"]["a0"] = 32
    write(path, record)
    with pytest.raises(ValueError, match="different frozen|identical eligible|unmatched generation"):
        analyze(tmp_path, figures=False)
    assert not (tmp_path / "analysis").exists()


@pytest.mark.parametrize("field", ["pool_sha256", "pool_signature"])
def test_prompt_contrast_rejects_different_joint_frozen_pool(tmp_path, field):
    study, states = study_fixture(tmp_path, seeds=(0,))
    # Keep every within-prompt selector/policy comparison internally consistent.
    # Only the cross-prompt comparison reveals the stale joint pool snapshot.
    for cell in states:
        if cell["prompt"] == "paper":
            path = _metric_path(tmp_path, cell, 32)
            record = json.loads(path.read_text())
            record[field] = "different-joint-paper-pool"
            write(path, record)
    with pytest.raises(ValueError, match=f"different frozen {field}"):
        analyze(tmp_path, figures=False)
    assert not (tmp_path / "analysis").exists()


def test_invalid_accuracy_or_uncertified_completed_selection_is_rejected(tmp_path):
    study, states = study_fixture(tmp_path, seeds=(0,))
    path = _metric_path(tmp_path, states[0], 32)
    record = json.loads(path.read_text())
    original = copy.deepcopy(record)
    record["accuracy"] = 2.0
    write(path, record)
    with pytest.raises(ValueError, match="Invalid accuracy"):
        analyze(tmp_path, figures=False)
    original["selection"]["certified_optimal"] = False
    write(path, original)
    with pytest.raises(ValueError, match="certified selection"):
        analyze(tmp_path, figures=False)


def test_pending_grid_has_all_summary_and_pair_rows_but_no_fake_values(tmp_path):
    study, states = study_fixture(tmp_path, seeds=(0,))
    for state in states:
        state["status"] = "pending"
        _metric_path(tmp_path, state, 32).unlink()
    write(tmp_path / "status.json", {"planned": len(states), "runs": states})
    result = analyze(tmp_path, figures=False)
    assert result["completed"] == 0 and len(result["summary"]) == 8
    assert all(row["accuracy_mean"] is None for row in result["summary"])
    assert all(row["n"] == 0 and row["accuracy_mean"] is None for row in result["paired_comparisons"])
