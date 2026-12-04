"""CPU integrity tests for paired prompt budgets and strict-flip study records."""
import copy
import json
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from diverse_cod import generate, run_global_study as runner, validate_cfe
from diverse_cod.global_select import select_global_candidates
from diverse_cod.select import InsufficientCandidates


def anchor(index):
    return {"id": f"a{index}", "text": f"Original text {index}.", "label": 1,
            "teacher_prediction": 0, "representation": [0., 0., 0.],
            "teacher_logits": [2., -1.], "teacher_probs": [.95, .05]}


def candidate(original, index, prompt="strategy", flip=True, valid=True, text=None):
    prediction = int(flip)
    return {
        "id": f"{prompt}-{original['id']}-{index:04d}", "anchor_id": original["id"],
        "text": text or f"Candidate {prompt} {original['id']} number {index}.",
        "label": prediction, "requested_label": 1, "teacher_prediction": prediction,
        "teacher_logits": [-1., 2.] if flip else [2., -1.],
        "teacher_probs": [.05, .95] if flip else [.95, .05],
        "representation": [1., float(index + 1), float((index + 1) ** 2)],
        "valid": bool(valid and flip),
        "rejection_reason": (None if flip else "teacher_nonflip") if valid else "formatting_or_model_tokens",
        "generation_metadata": {"candidate_index": index, "round": index // 16},
    }


def study_fixture(tmp_path, strict=False, rounds=3):
    originals = [anchor(i) for i in range(8)]
    study = {
        "artifacts_dir": str(tmp_path / "artifacts"), "original_count": 8,
        "cfe_per_anchor": 3, "generation_candidates": 16, "generation_max_rounds": rounds,
        "strict_generators": ["fixture"] if strict else [],
        "prompts": {"strategy": generate.PROMPT_VERSION, "paper": generate.PAPER_PROMPT_VERSION},
    }
    configs = {prompt: {
        "artifacts_dir": str(tmp_path / "artifacts" / "fixture" / prompt),
        "teacher_models": {"sst2": "fixture-teacher"}, "prompt_version": version,
        "generation_candidates": 16, "generation_batch_size": 4,
        "label_names": ["negative", "positive"], "task_description": "sentence sentiment classification",
    } for prompt, version in study["prompts"].items()}
    return study, originals, {"dev": [], "eval": []}, configs


def mock_generation(monkeypatch, rule, preexisting=0):
    """Produce cached raw attempts; callers still run the real eligibility logic."""
    calls = []
    cache = {}

    def generated(anchors, output_dir, config):
        prompt = "paper" if config["prompt_version"] == generate.PAPER_PROMPT_VERSION else "strategy"
        round_index = config["generation_round"]
        first = round_index * config["generation_candidates"]
        maximum = first + config["generation_candidates"]
        calls.append((prompt, round_index, tuple(a["id"] for a in anchors)))
        result = {}
        for a in anchors:
            rows = cache.setdefault((prompt, a["id"]),
                                    {i: rule(a, i, prompt) for i in range(preexisting)})
            for index in range(first, maximum):
                rows.setdefault(index, rule(a, index, prompt))
            result[a["id"]] = [copy.deepcopy(rows[i]) for i in sorted(rows)]
        return result

    monkeypatch.setattr(generate, "generate_candidates", generated)
    monkeypatch.setattr(validate_cfe, "validate_candidates",
                        lambda originals, pools, teacher, output, config: copy.deepcopy(pools))
    return calls


def test_planned_grid_is_600_unique_cells_with_correct_policy_scope():
    study = json.loads(Path("diverse_cod/config/global_selection_600.json").read_text())
    cells = runner.planned_cells(study)
    assert len(cells) == len({runner.cell_key(row) for row in cells}) == 600
    assert Counter(row["policy"] for row in cells) == {"nominal": 480, "strict": 120}
    assert {r["generator"] for r in cells if r["policy"] == "strict"} == {"phi35_mini"}
    assert Counter(row["prompt"] for row in cells) == {"strategy": 300, "paper": 300}
    assert Counter(row["condition"] for row in cells) == {"global_diverse": 300, "global_boundary": 300}
    assert all(row["status"] == "pending" for row in cells)
    assert len({str(runner.cell_path("results", row)) for row in cells}) == 600


def test_sanitization_rejects_nonflip_duplicates_and_split_overlap_symmetrically():
    originals = [anchor(i) for i in range(3)]
    pools = {
        "a0": [candidate(originals[0], 0, flip=False, text=" SAME candidate "),
               candidate(originals[0], 1, text=originals[2]["text"]),
               candidate(originals[0], 2, text="Dev text"),
               candidate(originals[0], 3, text="Eval text"),
               candidate(originals[0], 4, flip=False)],
        "a1": [candidate(originals[1], 0, text="same   candidate"),
               candidate(originals[1], 1)],
    }
    before = copy.deepcopy(pools)
    result = runner.sanitize_study_pools(
        pools, originals, {"dev": [{"text": "dev TEXT"}], "eval": [{"text": " EVAL text "}]})
    assert pools == before
    assert result["a0"][0]["rejection_reason"] == result["a1"][0]["rejection_reason"] == "cross_anchor_duplicate"
    assert all(row["rejection_reason"] == "overlap_original_dev_or_eval" for row in result["a0"][1:4])
    counts = runner.eligibility_counts(originals[:2], result)
    assert counts == {"nominal": {"a0": 1, "a1": 1}, "strict": {"a0": 0, "a1": 1}}


def test_trim_reused_attempts_preserves_exact_first_16_and_does_not_mutate_source():
    original = anchor(0)
    pools = {original["id"]: [candidate(original, i) for i in range(32)]}
    before = copy.deepcopy(pools)
    trimmed = runner.trim_attempts(pools, 16)
    assert trimmed["a0"] == before["a0"][:16]
    trimmed["a0"][0]["text"] = "changed"
    assert pools == before


def test_reused_future_attempts_do_not_expand_initial_prompt_budget(tmp_path, monkeypatch):
    study, originals, splits, configs = study_fixture(tmp_path)
    calls = mock_generation(monkeypatch, lambda a, i, p: candidate(a, i, p), preexisting=32)
    frozen = runner.prepare_paired_pools(study, "fixture", "sst2", 0, originals, splits, configs)
    assert len(calls) == 2
    assert frozen["attempts_per_anchor"] == {a["id"]: 16 for a in originals}
    for pool in frozen["pools"].values():
        assert all(len(rows) == 16 for rows in pool.values())
        assert all(row["generation_metadata"]["candidate_index"] < 16 for rows in pool.values() for row in rows)


def test_prompt_retries_use_union_of_deficient_anchors_and_equal_attempts(tmp_path, monkeypatch):
    study, originals, splits, configs = study_fixture(tmp_path)

    def rule(a, index, prompt):
        deficient = (prompt, a["id"]) in {("strategy", "a0"), ("paper", "a1")}
        return candidate(a, index, prompt, valid=not (deficient and 2 <= index < 16))

    calls = mock_generation(monkeypatch, rule)
    frozen = runner.prepare_paired_pools(study, "fixture", "sst2", 0, originals, splits, configs)
    assert calls == [("strategy", 0, tuple(a["id"] for a in originals)),
                     ("paper", 0, tuple(a["id"] for a in originals)),
                     ("strategy", 0, ("a0", "a1")), ("strategy", 1, ("a0", "a1")),
                     ("paper", 0, ("a0", "a1")), ("paper", 1, ("a0", "a1"))]
    assert frozen["history"][0]["deficient_anchor_ids"] == ["a0", "a1"]
    assert frozen["remaining_deficient"] == []
    assert frozen["attempts_per_anchor"] == {a["id"]: (32 if i < 2 else 16) for i, a in enumerate(originals)}
    for pool in frozen["pools"].values():
        assert {aid: len(rows) for aid, rows in pool.items()} == frozen["attempts_per_anchor"]


def test_phi_strict_deficit_drives_both_prompts_even_when_nominal_feasible(tmp_path, monkeypatch):
    study, originals, splits, configs = study_fixture(tmp_path, strict=True)

    def rule(a, index, prompt):
        flip = not (prompt == "strategy" and a["id"] == "a0" and index < 16)
        return candidate(a, index, prompt, flip=flip)

    calls = mock_generation(monkeypatch, rule)
    frozen = runner.prepare_paired_pools(study, "fixture", "sst2", 0, originals, splits, configs)
    first = frozen["history"][0]
    assert all(n >= 3 for prompt in first["eligibility"].values() for n in prompt["nominal"].values())
    assert first["eligibility"]["strategy"]["strict"]["a0"] == 0
    assert first["deficient_anchor_ids"] == ["a0"]
    assert [call for call in calls if call[1] == 1] == [("strategy", 1, ("a0",)), ("paper", 1, ("a0",))]
    assert frozen["required_policy"] == "strict" and frozen["remaining_deficient"] == []
    assert len(frozen["pools"]["strategy"]["a0"]) == len(frozen["pools"]["paper"]["a0"]) == 32


def test_retry_cap_freezes_infeasibility_and_resume_cannot_regenerate_or_change_pool(tmp_path, monkeypatch):
    study, originals, splits, configs = study_fixture(tmp_path, strict=True, rounds=2)
    calls = mock_generation(monkeypatch, lambda a, i, p: candidate(
        a, i, p, flip=not (p == "strategy" and a["id"] == "a0")))
    frozen = runner.prepare_paired_pools(study, "fixture", "sst2", 0, originals, splits, configs)
    assert len(calls) == 6 and len(frozen["history"]) == 2
    assert frozen["remaining_deficient"] == ["a0"]
    assert frozen["attempts_per_anchor"]["a0"] == 32
    with pytest.raises(InsufficientCandidates):
        select_global_candidates(originals, frozen["pools"]["strategy"], "global_boundary",
                                 require_teacher_flip=True, per_anchor=3)
    monkeypatch.setattr(generate, "generate_candidates", lambda *args, **kwargs: pytest.fail("Frozen pool regenerated"))
    assert runner.prepare_paired_pools(study, "fixture", "sst2", 0, originals, splits, configs) == frozen
    changed_configs = copy.deepcopy(configs)
    changed_configs["paper"]["generation_temperature"] = .5
    with pytest.raises(ValueError, match="signature/checksum"):
        runner.prepare_paired_pools(study, "fixture", "sst2", 0, originals, splits, changed_configs)
    path = Path(study["artifacts_dir"]) / "fixture/paired_pools/sst2/seed0/final.json"
    corrupted = copy.deepcopy(frozen)
    corrupted["pools"]["paper"]["a0"][0]["text"] = "Tampered candidate"
    path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="signature/checksum"):
        runner.prepare_paired_pools(study, "fixture", "sst2", 0, originals, splits, configs)


def test_new_cross_anchor_duplicate_reenters_anchor_and_fills_skipped_blocks(tmp_path, monkeypatch):
    study, originals, splits, configs = study_fixture(tmp_path, rounds=3)

    def rule(a, index, prompt):
        valid = True
        text = None
        if prompt == "strategy":
            if a["id"] == "a0":
                valid = not 2 <= index < 16
                if index == 16:
                    text = "New cross-anchor collision"
            if a["id"] == "a1":
                valid = not 3 <= index < 16
                if index == 0:
                    text = "New cross-anchor collision"
        return candidate(a, index, prompt, valid=valid, text=text)

    calls = mock_generation(monkeypatch, rule)
    frozen = runner.prepare_paired_pools(study, "fixture", "sst2", 0, originals, splits, configs)
    assert [row["deficient_anchor_ids"] for row in frozen["history"]] == [["a0"], ["a1"], []]
    # a1 skipped generation round1, then needed it filled when re-entering at2.
    assert ("strategy", 1, ("a1",)) in calls and ("paper", 1, ("a1",)) in calls
    assert frozen["attempts_per_anchor"]["a0"] == 32
    assert frozen["attempts_per_anchor"]["a1"] == 48
    for pool in frozen["pools"].values():
        assert [row["generation_metadata"]["candidate_index"] for row in pool["a1"]] == list(range(48))
        assert {aid: len(rows) for aid, rows in pool.items()} == frozen["attempts_per_anchor"]


def test_training_records_keep_original_labels_and_apply_policy_without_mutation():
    originals = [anchor(i) for i in range(8)]
    chosen = [candidate(a, i, flip=False) for a in originals for i in range(3)]
    before = copy.deepcopy(chosen)
    nominal = runner.training_records(originals, chosen, strict=False)
    assert len(nominal) == 32 and nominal[:8] == originals
    assert all(row["label"] == 1 and row["teacher_prediction"] == 0 for row in nominal[8:])
    assert chosen == before
    with pytest.raises(ValueError, match="did not flip"):
        runner.training_records(originals, chosen, strict=True)
    flipped = [candidate(a, i) for a in originals for i in range(3)]
    strict = runner.training_records(originals, flipped, strict=True)
    assert strict[:8] == originals and all(row["label"] == row["teacher_prediction"] == 1 for row in strict[8:])
    flipped[0]["requested_label"] = 0
    with pytest.raises(ValueError, match="missed its target"):
        runner.training_records(originals, flipped, strict=True)


def test_training_records_reject_wrong_budget_duplicate_ids_and_normalized_text():
    originals = [anchor(i) for i in range(8)]
    chosen = [candidate(a, i) for a in originals for i in range(3)]
    with pytest.raises(ValueError, match="Incorrect training budget"):
        runner.training_records(originals, chosen[:-1], strict=False)
    duplicate_id = copy.deepcopy(chosen)
    duplicate_id[1]["id"] = duplicate_id[0]["id"]
    with pytest.raises(ValueError, match="duplicate IDs"):
        runner.training_records(originals, duplicate_id, strict=False)
    chosen[0]["text"] = "  " + originals[-1]["text"].upper() + "  "
    with pytest.raises(ValueError, match="Duplicate training text"):
        runner.training_records(originals, chosen, strict=False)


def test_select_then_train_reuses_frozen_selection_metadata_without_resolving(tmp_path, monkeypatch):
    from diverse_cod import global_select

    study, originals, splits, configs = study_fixture(tmp_path)
    study.update(experiment="fixture", results_dir=str(tmp_path / "results"),
                 source_root=str(tmp_path / "source"), budget=32,
                 generator_configs={"fixture": "diverse_cod/config/generator_suite_qwen3.json"},
                 datasets=["sst2"], seeds=[0], methods=["global_diverse", "global_boundary"],
                 selection_time_limit=60., protocol={"test": "resume"})
    pools = {p: {a["id"]: [candidate(a, i, p) for i in range(3)] for a in originals}
             for p in study["prompts"]}
    frozen = {"pools": pools, "signature": "frozen-pool", "pools_sha256": runner.fingerprint(pools),
              "attempts_per_anchor": {a["id"]: 16 for a in originals}}
    monkeypatch.setattr(runner, "copy_cache", lambda *args: None)
    monkeypatch.setattr(runner, "load_dataset_inputs", lambda *args: ({0: originals}, [], splits))
    monkeypatch.setattr(runner, "make_configs", lambda *args: configs)
    monkeypatch.setattr(runner, "prepare_paired_pools", lambda *args: frozen)
    selected_calls = []

    def selected(anchors, pool, method, **kwargs):
        selected_calls.append(method)
        return ([row for a in anchors for row in pool[a["id"]]],
                {"seconds": len(selected_calls) / 7., "certified_optimal": True})

    monkeypatch.setattr(global_select, "select_global_candidates", selected)
    runner.run(study, stage="select")
    assert len(selected_calls) == 4
    paths = sorted(Path(study["results_dir"]).rglob("selection.json"))
    prior_files = {p: p.read_bytes() for p in paths}
    prior_metadata = {str(p.parent): json.loads(data)["metadata"] for p, data in prior_files.items()}
    assert len(paths) == 4
    monkeypatch.setattr(global_select, "select_global_candidates",
                        lambda *args, **kwargs: pytest.fail("Saved selection recomputed"))
    trained = []
    fake_distill = ModuleType("diverse_cod.distill")

    def distill(records, evaluation, config, output, metadata):
        assert len(records) == 32 and records[:8] == originals
        assert metadata == prior_metadata[str(output)]
        trained.append(str(output))
        return {"accuracy": .5, "macro_f1": .4}

    fake_distill.distill = distill
    monkeypatch.setitem(sys.modules, "diverse_cod.distill", fake_distill)
    runner.run(study, stage="all")
    assert len(trained) == 4
    assert all(p.read_bytes() == data for p, data in prior_files.items())
    status = json.loads((Path(study["results_dir"]) / "status.json").read_text())
    assert status["counts"] == {"completed": 4}
