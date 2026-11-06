"""Unit fixtures exercise statistics only; they are not experiment evidence."""
import json
import pytest
from diverse_cod.analyze import summarize, paired_comparisons, load_completed


def test_seed_summary_does_not_invent_one_run_uncertainty():
    stats = summarize([0.75])
    assert stats == {"n": 1, "mean": .75, "sd": None, "ci95_low": None, "ci95_high": None}


def test_paired_comparison_matches_seed_not_input_order():
    rows = [
        {"dataset": "sst2", "budget": 32, "seed": 1, "condition": "random_8", "accuracy": .70},
        {"dataset": "sst2", "budget": 32, "seed": 0, "condition": "diverse_8", "accuracy": .90},
        {"dataset": "sst2", "budget": 32, "seed": 0, "condition": "random_8", "accuracy": .85},
        {"dataset": "sst2", "budget": 32, "seed": 2, "condition": "diverse_8", "accuracy": .10},
    ]
    paired = paired_comparisons(rows)
    assert len(paired) == 1
    assert paired[0]["mean"] == pytest.approx(.05)
    assert paired[0]["paired_seeds"] == "[0]"
    assert paired[0]["n"] == 1
    assert not paired[0]["complete_primary_pairing"]


def test_five_seed_t_interval_is_over_seeds():
    stats = summarize([.7, .72, .74, .76, .78])
    assert stats["mean"] == pytest.approx(.74)
    assert stats["sd"] == pytest.approx(.0316227766016838)
    assert stats["ci95_low"] == pytest.approx(.700735, abs=1e-6)
    assert stats["ci95_high"] == pytest.approx(.779265, abs=1e-6)


def test_duplicate_experiment_cannot_be_silently_aggregated(tmp_path):
    row = dict(dataset="sst2", budget=32, seed=0, condition="kd", real_count=32,
               total_count=32, accuracy=.7, macro_f1=.7, agreement=.8, status="completed")
    for name in ("first", "second"):
        path = tmp_path / name
        path.mkdir()
        (path / "metrics.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Duplicate experiment"):
        load_completed(tmp_path)


def test_nonfinite_or_empty_results_rejected():
    with pytest.raises(ValueError): summarize([])
    with pytest.raises(ValueError): summarize([float("nan")])
