"""Synthetic fixtures check portable analysis, pairing, and study-scope accounting."""
import json

import pytest

from diverse_cod.analyze_generator_suite import DATASETS, GENERATORS, downstream_rows, quality_rows
from diverse_cod.summarize_studies import (
    bootstrap_interval, comparability_rows, generator_summary, paired_effect, scoped_inventory,
)


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_portable_quality_deduplicates_candidate_ids_across_seeds(tmp_path):
    rows = [
        dict(id="flip", rejection_reason=None, teacher_prediction=1, requested_label=1,
             normalized_edit_distance=.2, generation_metadata={"hit_token_limit": True}),
        dict(id="nonflip", rejection_reason="teacher_nonflip", teacher_prediction=0, requested_label=1,
             normalized_edit_distance=.4, generation_metadata={"hit_token_limit": False}),
        dict(id="duplicate", rejection_reason="duplicate_text", teacher_prediction=1, requested_label=1,
             normalized_edit_distance=.8, generation_metadata={"hit_token_limit": False}),
    ]
    for seed in [0, 1]:
        put_json(tmp_path / f"evidence/generator_suite/example/validated/sst2/seed{seed}/candidate_diagnostics.json",
                 {"candidates": rows})
    result, = quality_rows("example", tmp_path, datasets=["sst2"], seeds=[0, 1])
    assert result["candidates"] == 3
    assert result["surface_valid_rate"] == pytest.approx(2 / 3)
    assert result["teacher_target_agreement"] == .5
    assert result["mean_normalized_edit_distance"] == pytest.approx(.3)
    assert result["duplicate_rate"] == pytest.approx(1 / 3)
    assert result["token_limit_rate"] == pytest.approx(1 / 3)
    assert not (tmp_path / "artifacts").exists()


def test_downstream_needs_no_candidate_evidence_and_pairs_available_seeds(tmp_path):
    for seed, condition, accuracy in [(0, "cod", .7), (0, "kd", .6), (1, "cod", .2)]:
        put_json(tmp_path / f"results/generator_suite/example/sst2/k32/seed{seed}/{condition}/metrics.json",
                 {"accuracy": accuracy, "status": "completed"})
    rows = downstream_rows("example", tmp_path, datasets=["sst2"], seeds=[0, 1])
    delta = next(r for r in rows if r["condition"] == "cod_minus_kd")
    assert delta["n"] == 1
    assert delta["accuracy_mean"] == pytest.approx(.1)
    assert json.loads(delta["missing_seeds"]) == [1]
    missing = next(r for r in rows if r["condition"] == "diverse_minus_random")
    assert missing["n"] == 0 and missing["accuracy_mean"] is None
    assert missing["accuracy_sd"] is None


def test_paired_effect_interval_follows_the_requested_contrast_direction():
    records = []
    for seed, improvement in enumerate([.01, .02, .03, .04, .05]):
        records += [dict(dataset="sst2", budget=32, seed=seed, condition="kd", accuracy=.5),
                    dict(dataset="sst2", budget=32, seed=seed, condition="cod", accuracy=.5 + improvement)]
    forward = paired_effect(records[::-1], "sst2", "cod", "kd", range(5))
    reverse = paired_effect(records, "sst2", "kd", "cod", range(5))
    assert forward["mean_pp"] == pytest.approx(3)
    assert forward["paired_seeds"] == list(range(5))
    assert forward["t_ci95_pp"] == pytest.approx([-reverse["t_ci95_pp"][1], -reverse["t_ci95_pp"][0]])
    assert forward["t_ci95_pp"][0] > 0


def test_catalog_preserves_history_but_excludes_unplanned_pending_cells(tmp_path):
    row = dict(dataset="sst2", budget=32, seed=0, condition="kd", accuracy=.7,
               macro_f1=.6, agreement=.8, real_count=32, total_count=32, status="completed")
    put_json(tmp_path / "results/example/sst2/k32/seed0/kd/metrics.json", row)
    status_path = tmp_path / "results/example/status.json"
    put_json(status_path, {"runs": [row, dict(dataset="sst2", budget=32, seed=0, condition="real_4", status="pending")]})
    original = status_path.read_bytes()
    result = scoped_inventory(tmp_path, "results/example", {("sst2", 32, 0, "kd")})
    assert result["reported_scope_status_counts"] == {"completed": 1}
    assert result["historical_status_counts"] == {"completed": 1, "pending": 1}
    assert result["historical_status_records_outside_reported_scope"] == 1
    assert status_path.read_bytes() == original


def test_confirmation_bootstrap_is_seeded_and_retains_negative_direction():
    expected = [-25.15, -.15]
    assert bootstrap_interval([-17.35, -.15, -25.15]) == pytest.approx(expected)
    assert bootstrap_interval([-17.35, -.15, -25.15]) == bootstrap_interval([-17.35, -.15, -25.15])
    with pytest.raises(ValueError):
        bootstrap_interval([])


def quality_fixture():
    return [dict(generator=generator, dataset=dataset, surface_valid_rate=.8,
                 teacher_target_agreement=.7, mean_normalized_edit_distance=.3,
                 duplicate_rate=.1, token_limit_rate=.02)
            for generator in GENERATORS for dataset in DATASETS]


def test_comparability_requires_all_three_diagnostics_within_band():
    quality = quality_fixture()
    quality[0]["teacher_target_agreement"] = .9
    rows = comparability_rows(quality)
    assert len(rows) == 36
    assert sum(not row["all_bands_met"] for row in rows) == 3
    row = next(r for r in rows if r["generator_a"] == GENERATORS[0] and r["dataset"] == DATASETS[0])
    assert row["surface_valid_rate_within_band"]
    assert not row["teacher_target_agreement_within_band"]


def test_generator_ties_are_not_wins_and_four_tests_get_holm_correction():
    downstream = []
    for generator in GENERATORS:
        for contrast in ["cod_minus_kd", "diverse_minus_random", "diverse_minus_cod"]:
            effects = [.01, .02, .03, 0, -.01, .04] if contrast == "cod_minus_kd" else [.01, .02, .03, .04, .05, .06]
            for dataset, effect in zip(DATASETS, effects):
                downstream.append(dict(generator=generator, dataset=dataset, condition=contrast,
                                       accuracy_mean=effect, n=5, missing_seeds="[]"))
    result = generator_summary(downstream, quality_fixture())
    for row in result:
        assert row["contrasts"]["cod_minus_kd"]["dataset_wins"] == 4
        assert row["contrasts"]["cod_minus_kd"]["dataset_ties"] == 1
        assert row["diversity_wilcoxon"]["p_unadjusted"] == .03125
        assert row["diversity_wilcoxon"]["p_holm_four_generators"] == .125
