"""Small deterministic fixtures test invariants; these are not research evidence."""
import copy
import math

import numpy as np
import pytest

from diverse_cod.data import (assert_disjoint, condition_specs, deduplicate_splits,
                              nested_anchors, normalize_text, split_training)
from diverse_cod.evaluate import classification_metrics
from diverse_cod.select import InsufficientCandidates, eligible_pool, select_candidates


def record(i, label=0, text=None):
    return {"id": str(i), "label": label, "text": text or f"movie {i}"}


def test_nested_balanced_paired_anchors():
    records = [record(i, i % 2) for i in range(100)]
    selected = nested_anchors(records, 42, 64)
    assert selected == nested_anchors(list(reversed(records)), 42, 64)
    assert selected[:32] == nested_anchors(records, 42, 32)
    assert selected != nested_anchors(records, 43, 64)
    for n in (4, 8, 16, 32, 64):
        assert sum(r["label"] for r in selected[:n]) == n // 2
        assert len({r["id"] for r in selected[:n]}) == n
    with pytest.raises(ValueError):
        nested_anchors(records[:5], 42, 8)


def test_no_split_leakage_and_evaluation_text_priority():
    splits = {"train": [record(1, text=" A movie "), record(2)],
              "dev": [record(3, text="different"), record(4, text="MOVIE 2")],
              "eval": [record(5, text="a MOVIE"), record(6, text="evaluation")]}
    with pytest.raises(ValueError):
        assert_disjoint(splits)
    cleaned, removed = deduplicate_splits(splits)
    assert cleaned["eval"] == splits["eval"]
    assert cleaned["train"] == []
    assert removed["train"]["duplicate"] == 2
    assert_disjoint(cleaned)
    assert normalize_text("A\n&amp; B") == "a & b"


def test_dev_selection_is_only_from_train():
    records = [record(i, i % 2) for i in range(40)]
    train, dev = split_training(records, seed=8, dev_size=10)
    assert len(train) == 30 and len(dev) == 10
    assert sum(r["label"] for r in dev) == 5
    assert {r["id"] for r in train}.isdisjoint(r["id"] for r in dev)
    assert split_training(list(reversed(records)), 8, 10) == (train, dev)


def test_historical_balanced_dev_sampling_is_distinct_from_later_proportional_sampling():
    records = [record(i, 0 if i < 20 else 1) for i in range(100)]
    train, balanced = split_training(records, 1729, 10, dev_sampling='balanced')
    # Independently recovered from split_training in commit 9b38edd.
    assert [row['id'] for row in balanced] == ['15', '17', '2', '22', '52', '7', '76', '8', '87', '89']
    assert sum(row['label'] for row in balanced) == 5
    assert {row['id'] for row in train}.isdisjoint(row['id'] for row in balanced)
    _, proportional = split_training(records, 1729, 10, dev_sampling='proportional')
    assert sum(row['label'] for row in proportional) == 8
    with pytest.raises(ValueError, match='even dev_size'):
        split_training(records, 1729, 9, dev_sampling='balanced')
    with pytest.raises(ValueError, match='dev_sampling'):
        split_training(records, 1729, 10, dev_sampling='typo')


def test_multiclass_splits_anchors_and_metrics():
    records = [record(i, i % 3) for i in range(90)]
    train, dev = split_training(records, seed=4, dev_size=10)
    assert len(dev) == 10
    counts = [sum(row["label"] == label for row in dev) for label in range(3)]
    assert max(counts) - min(counts) <= 1
    anchors = nested_anchors(train, seed=5, max_count=10)
    counts = [sum(row["label"] == label for row in anchors) for label in range(3)]
    assert max(counts) - min(counts) <= 1
    metrics = classification_metrics([0, 1, 2, 2], [0, 2, 2, 1])
    assert metrics["accuracy"] == .5
    assert metrics["macro_f1"] == pytest.approx((1 + 0 + .5) / 3)


@pytest.mark.parametrize("k", [16, 32, 64])
def test_fixed_budget_conditions(k):
    specs = condition_specs(k)
    assert len(specs) == 9
    assert len({s["name"] for s in specs}) == 9
    for spec in specs:
        assert spec["original_count"] * (1 + spec["cfe_per_anchor"]) == spec["total_count"]
    assert all(spec["total_count"] == k for spec in specs[:6])
    assert [spec["original_count"] for spec in specs[6:]] == [k // 2, k // 4, k // 8]


def fixture_pool():
    anchor = {**record("anchor", 1, "excellent movie"), "teacher_prediction": 1,
              "representation": [2., 3.], "teacher_probs": [.1, .9]}
    vectors = {"a": [1, 0], "b": [0, 1], "c": [-1, 0], "d": [0, -1], "e": [1, 1]}
    candidates = [{**record(name, 0, f"bad movie {name}"), "representation": (np.array(v) + [2, 3]).tolist(),
                   "teacher_prediction": 0, "teacher_probs": [.9, .1], "valid": True,
                   "edit_distance": i + 2, "normalized_edit_distance": .3}
                  for i, (name, v) in enumerate(vectors.items())]
    return anchor, candidates


def test_greedy_max_min_angular_selection_and_ties():
    anchor, candidates = fixture_pool()
    selected, meta = select_candidates(anchor, candidates, 3, "diverse", 99)
    assert [r["id"] for r in selected] == ["a", "c", "b"]
    assert math.isclose(meta["min_pairwise_angle"], math.pi / 2)
    assert math.isclose(meta["mean_pairwise_angle"], 2 * math.pi / 3)
    assert select_candidates(anchor, list(reversed(candidates)), 3, "diverse", 1)[0] == selected


def test_random_uses_exact_same_pool_and_seed():
    anchor, candidates = fixture_pool()
    diverse, dm = select_candidates(anchor, candidates, 3, "diverse", 7)
    random, rm = select_candidates(anchor, candidates, 3, "random", 7)
    assert dm["pool_sha256"] == rm["pool_sha256"]
    assert dm["eligible_ids"] == rm["eligible_ids"]
    assert random == select_candidates(anchor, list(reversed(candidates)), 3, "random", 7)[0]
    assert len({r["id"] for r in random}) == 3


def test_invalid_and_duplicate_directions_are_not_padded():
    anchor, good = fixture_pool()
    bad = []
    for identifier, changes in [
        ("f", {"text": anchor["text"]}),
        ("g", {"teacher_prediction": 1, "label": 1}),
        ("h", {"representation": anchor["representation"]}),
        ("i", {"representation": [math.nan, 0]}),
        ("j", {"representation": [4, 3]}),  # same direction as a
        ("k", {"text": good[0]["text"]}),
        ("l", {"valid": False}),
        ("m", {"label": 1}),
    ]:
        row = copy.deepcopy(good[0])
        row.update({"id": identifier, "text": f"bad new {identifier}"})
        row.update(changes)
        bad.append(row)
    pool = eligible_pool(anchor, good + bad)
    assert [r["id"] for r in pool] == [r["id"] for r in good]
    with pytest.raises(InsufficientCandidates, match="requested 7, eligible 5"):
        select_candidates(anchor, good + bad, 7)
    selected, meta = select_candidates(anchor, good + bad, 3)
    assert sum(meta["rejected"].values()) == len(bad)
    assert meta["candidate_pool_size"] == 5


def test_teacher_flip_is_relative_to_teacher_not_human_label():
    anchor, candidates = fixture_pool()
    anchor["label"] = 0  # teacher misclassifies this real anchor; retain it
    assert len(eligible_pool(anchor, candidates)) == 5


def test_metrics_known_values_and_alignment_validation():
    result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1])
    assert result["accuracy"] == .75
    assert result["macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    assert result["agreement"] == .75
    assert result["n_eval"] == 4
    assert classification_metrics([0], [0])["macro_f1"] == .5
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [0])
    with pytest.raises(ValueError):
        classification_metrics([0], [0], [0, 1])
    with pytest.raises(ValueError):
        classification_metrics([], [])
