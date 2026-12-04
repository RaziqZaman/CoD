"""Exact tiny fixtures validate objectives and proofs, not research performance."""
import copy
from itertools import combinations, product
from types import SimpleNamespace

import numpy as np
import pytest

from diverse_cod import global_select
from diverse_cod.global_select import SelectionNotCertified, select_global_candidates
from diverse_cod.select import InsufficientCandidates, _pool


def fixture(vectors_by_anchor, margins=None):
    anchors, pools = [], {}
    for a, vectors in enumerate(vectors_by_anchor):
        base = np.full(len(vectors[0]), 10.0 * a)
        anchor = {"id": f"anchor{a}", "text": f"original {a}", "label": 0,
                  "teacher_prediction": 0, "representation": base.tolist()}
        anchors.append(anchor)
        pools[anchor["id"]] = [
            {"id": f"{a}_{i}", "anchor_id": anchor["id"], "text": f"rewrite {a} {i}",
             "label": 1, "requested_label": 1, "teacher_prediction": 1,
             "teacher_logits": [0.0, float(margins[a][i]) if margins else 1.0],
             "teacher_probs": [0.2, 0.8], "representation": (base + vector).tolist(),
             "valid": True}
            for i, vector in enumerate(np.asarray(vectors, dtype=float))]
    return anchors, pools


def brute_force(anchors, pools, quota):
    directions, ids, choices = [], [], []
    offset = 0
    for anchor in anchors:
        rows, unit, _ = _pool(anchor, pools[anchor["id"]], require_teacher_flip=False)
        directions.extend(unit)
        ids.extend(row["id"] for row in rows)
        choices.append(list(combinations(range(offset, offset + len(rows)), quota)))
        offset += len(rows)
    unit = np.asarray(directions)
    distances = np.clip(1 - unit @ unit.T, 0, 2)
    best, best_indices = -1, None
    for groups in product(*choices):
        selected = tuple(i for group in groups for i in group)
        sub = distances[np.ix_(selected, selected)]
        score = float(sub[np.triu_indices(len(selected), 1)].min())
        if score > best:
            best, best_indices = score, selected
    return best, [ids[i] for i in best_indices]


def test_exact_global_objective_and_canonical_ties_match_exhaustive_search():
    rng = np.random.default_rng(81)
    anchors, pools = fixture([rng.normal(size=(4, 3)) for _ in range(3)])
    best, ids = brute_force(anchors, pools, 2)
    selected, meta = select_global_candidates(anchors, pools, "global_diverse", per_anchor=2)
    assert meta["objective_value"] == best
    assert [r["id"] for r in selected] == ids
    assert meta["certified_optimal"]
    assert meta["proof"]["lexicographic_ties_certified"]
    assert meta["proof"]["lower_bound"] == meta["proof"]["upper_bound"] == best
    assert all(len(a["selected_ids"]) == 2 for a in meta["per_anchor"])
    assert meta["selected_count"] == 6
    reversed_pools = {key: list(reversed(rows)) for key, rows in pools.items()}
    again, again_meta = select_global_candidates(anchors, reversed_pools, "global_diverse", per_anchor=2)
    assert again == selected
    assert again_meta["pool_sha256"] == meta["pool_sha256"]


def test_global_objective_includes_cross_anchor_pairs_and_uses_own_anchor_origin():
    anchors, pools = fixture([[[1, 0], [0, 1]], [[1, 0], [-1, 0]]])
    selected, meta = select_global_candidates(anchors, pools, "global_diverse", per_anchor=1)
    # Independent quota-one selectors pick the first direction twice (distance0).
    assert [r["id"] for r in selected] == ["0_0", "1_1"]
    assert meta["objective_value"] == 2.0
    moved_anchors, moved_pools = copy.deepcopy((anchors, pools))
    moved_anchors[1]["representation"] = [1000.0, -400.0]
    for before, after in zip(pools["anchor1"], moved_pools["anchor1"]):
        after["representation"] = (np.asarray(before["representation"]) + [990, -410]).tolist()
    moved, _ = select_global_candidates(moved_anchors, moved_pools, "global_diverse", per_anchor=1)
    assert [r["id"] for r in moved] == [r["id"] for r in selected]


def test_equally_optimal_subsets_use_lexicographic_ties_and_shared_pool():
    anchors, pools = fixture([[[1, 0], [-1, 0]], [[1, 0], [-1, 0]]])
    diverse, diverse_meta = select_global_candidates(anchors, pools, "global_diverse", per_anchor=1)
    _, boundary_meta = select_global_candidates(anchors, pools, "global_boundary", per_anchor=1)
    assert [r["id"] for r in diverse] == ["0_0", "1_1"]
    assert diverse_meta["pool_sha256"] == boundary_meta["pool_sha256"]
    assert diverse_meta["eligible_ids"] == boundary_meta["eligible_ids"]


def test_boundary_exact_additive_objective_and_id_ties_on_either_teacher_side():
    anchors, pools = fixture([[[1, 0], [0, 1], [-1, 0]], [[1, 0], [0, 1], [-1, 0]]],
                             margins=[[0.1, -0.1, 2.0], [0.4, -0.2, 0.8]])
    pools["anchor0"][1].update(teacher_prediction=0, valid=False, rejection_reason="teacher_nonflip")
    pools["anchor1"][1].update(teacher_prediction=0, valid=False, rejection_reason="teacher_nonflip")
    selected, meta = select_global_candidates(anchors, pools, "global_boundary", per_anchor=1)
    assert [r["id"] for r in selected] == ["0_0", "1_1"]
    assert meta["objective_value"] == pytest.approx(0.3)
    assert meta["proof"]["solver_calls"] == []
    assert meta["certified_optimal"]
    strict, strict_meta = select_global_candidates(
        anchors, pools, "global_boundary", per_anchor=1, require_teacher_flip=True)
    assert [r["id"] for r in strict] == ["0_0", "1_0"]
    assert strict_meta["pool_sha256"] != meta["pool_sha256"]


def test_strict_rejects_wrong_target_even_if_teacher_flips():
    anchors, pools = fixture([[[1, 0], [0, 1]]])
    pools["anchor0"][0].update(teacher_prediction=2, label=2,
                               teacher_logits=[0, 0, 1], requested_label=1)
    with pytest.raises(InsufficientCandidates, match="eligible 1"):
        select_global_candidates(anchors, pools, "global_boundary", per_anchor=2,
                                 require_teacher_flip=True)


def test_missing_quota_is_infeasible_and_never_padded():
    anchors, pools = fixture([[[1, 0], [0, 1]]])
    with pytest.raises(InsufficientCandidates, match="requested 3, eligible 2"):
        select_global_candidates(anchors, pools, "global_diverse")


def test_cross_anchor_duplicates_and_original_matches_excluded_for_both_methods():
    anchors, pools = fixture([[[1, 0], [0, 1], [-1, 0]], [[1, 0], [0, 1], [-1, 0]]])
    pools["anchor0"][0]["text"] = pools["anchor1"][0]["text"] = "shared rewrite"
    pools["anchor0"][1]["text"] = anchors[1]["text"]
    for method in ("global_diverse", "global_boundary"):
        selected, meta = select_global_candidates(anchors, pools, method, per_anchor=1)
        assert "0_0" not in meta["eligible_ids"] and "1_0" not in meta["eligible_ids"]
        assert "0_1" not in meta["eligible_ids"]
        assert meta["per_anchor"][0]["rejected"]["matches_original"] == 1


def test_surface_invalid_duplicate_does_not_remove_valid_other_anchor_candidate():
    anchors, pools = fixture([[[1, 0], [0, 1]], [[1, 0], [0, 1]]])
    pools["anchor0"][0]["text"] = pools["anchor1"][0]["text"] = "shared rewrite"
    pools["anchor1"][0].update(valid=False, rejection_reason="generation_token_limit")
    for method in ("global_diverse", "global_boundary"):
        _, meta = select_global_candidates(anchors, pools, method, per_anchor=1)
        assert "0_0" in meta["eligible_ids"]
        assert "1_0" not in meta["eligible_ids"]
        assert meta["per_anchor"][1]["rejected"]["validation_failure"] == 1


def test_timeout_does_not_return_an_uncertified_training_subset(monkeypatch):
    anchors, pools = fixture([[[1, 0], [0, 1]], [[1, 0], [-1, 0]]])
    monkeypatch.setattr(global_select, "milp", lambda **kwargs: SimpleNamespace(
        status=1, x=None, message="Time limit reached"))
    with pytest.raises(SelectionNotCertified, match="Time limit") as caught:
        select_global_candidates(anchors, pools, "global_diverse", per_anchor=1)
    assert caught.value.metadata["certified_optimal"] is False
    assert caught.value.metadata["solver_calls"][0]["status"] == 1


def test_timeout_during_canonicalization_returns_no_subset_even_after_objective_proof(monkeypatch):
    anchors, pools = fixture([[[1, 0], [-1, 0]], [[1, 0], [-1, 0]]])
    results = iter([SimpleNamespace(status=0, x=np.array([0, 1, 1, 0]), message="feasible"),
                    SimpleNamespace(status=1, x=None, message="Time limit reached")])
    monkeypatch.setattr(global_select, "milp", lambda **kwargs: next(results))
    with pytest.raises(SelectionNotCertified) as caught:
        select_global_candidates(anchors, pools, "global_diverse", per_anchor=1)
    assert caught.value.metadata["certified_optimal"] is True
    assert caught.value.metadata["lexicographic_ties_certified"] is False
    assert caught.value.metadata["solver_calls"][-1]["phase"] == "lexicographic_tie_break"


def test_invalid_solver_witness_cannot_produce_a_certificate(monkeypatch):
    anchors, pools = fixture([[[1, 0], [0, 1]], [[1, 0], [-1, 0]]])
    monkeypatch.setattr(global_select, "milp", lambda **kwargs: SimpleNamespace(
        status=0, x=np.ones(4), message="fake optimal"))
    with pytest.raises(SelectionNotCertified, match="invalid selection witness"):
        select_global_candidates(anchors, pools, "global_diverse", per_anchor=1)


def test_single_possible_subset_needs_no_solver(monkeypatch):
    anchors, pools = fixture([[[1, 0]], [[0, 1]]])
    monkeypatch.setattr(global_select, "milp", lambda **kwargs: pytest.fail("unnecessary solve"))
    selected, meta = select_global_candidates(anchors, pools, "global_diverse", per_anchor=1)
    assert len(selected) == 2 and meta["objective_value"] == 1
    assert meta["certified_optimal"] and meta["proof"]["solver_calls"] == []


def test_boundary_multiclass_uses_top_two_gap_and_requires_finite_logits():
    anchors, pools = fixture([[[1, 0], [0, 1]]])
    pools["anchor0"][0]["teacher_logits"] = [8.0, 7.9, -20.0]
    pools["anchor0"][1]["teacher_logits"] = [2.0, 0.0, 1.5]
    selected, meta = select_global_candidates(anchors, pools, "global_boundary", per_anchor=1)
    assert selected[0]["id"] == "0_0"
    assert meta["objective_value"] == pytest.approx(0.1)
    pools["anchor0"][0]["teacher_logits"] = [np.nan, 0]
    with pytest.raises(ValueError, match="finite teacher logits"):
        select_global_candidates(anchors, pools, "global_boundary", per_anchor=1)
