"""Certified finite-pool selection with a fixed quota for every original.

Global diversity maximizes the minimum cosine distance over ALL selected
own-anchor displacement directions, including pairs from different originals.
Boundary selection minimizes the sum of teacher top-two logit gaps. For a binary
teacher this is exactly the absolute logit margin, on either predicted side.
These objectives are proxies, not claims of optimal downstream accuracy.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack

from .data import normalize_text
from .select import InsufficientCandidates, _example_statistics, _pool, direction_statistics


class SelectionNotCertified(RuntimeError):
    """Selection stopped without the requested optimality/canonicality proof."""

    def __init__(self, message, metadata=None):
        super().__init__(message)
        self.metadata = metadata or {}


def _margin(record):
    logits = np.asarray(record.get("teacher_logits", []), dtype=np.float64)
    if logits.ndim != 1 or len(logits) < 2 or not np.isfinite(logits).all():
        raise ValueError(f"Candidate {record['id']}: finite teacher logits required")
    top = np.partition(logits, -2)[-2:]
    return float(np.max(top) - np.min(top))


def _prepare(anchors, pools, per_anchor, require_teacher_flip):
    """Apply shared eligibility and reject cross-anchor text duplicates."""
    original_texts = {normalize_text(a["text"]) for a in anchors}
    owners_by_text = defaultdict(set)
    for anchor in anchors:
        for row in pools.get(anchor["id"], []):
            potentially_eligible = row.get("valid") is not False or row.get("rejection_reason") in {
                "teacher_nonflip", "wrong_target_class"}
            if potentially_eligible:
                owners_by_text[normalize_text(row["text"])].add(anchor["id"])
    records, vectors, owners, details = [], [], [], []
    for index, anchor in enumerate(anchors):
        raw = pools.get(anchor["id"], [])
        cleaned, extra_rejected = [], Counter()
        for row in raw:
            if row.get("anchor_id", anchor["id"]) != anchor["id"]:
                raise ValueError(f"Candidate {row['id']} belongs to a different anchor")
            key = normalize_text(row["text"])
            if key in original_texts:
                extra_rejected["matches_original"] += 1
            elif len(owners_by_text[key]) > 1:
                extra_rejected["cross_anchor_duplicate"] += 1
            elif (require_teacher_flip and row.get("requested_label") is not None
                  and row.get("teacher_prediction") != row["requested_label"]):
                extra_rejected["wrong_target_class"] += 1
            else:
                cleaned.append(row)
        eligible, directions, rejected = _pool(
            anchor, cleaned, require_teacher_flip=require_teacher_flip)
        rejected = dict(Counter(rejected) + extra_rejected)
        if len(eligible) < per_anchor:
            raise InsufficientCandidates(
                f"Anchor {anchor['id']}: requested {per_anchor}, eligible {len(eligible)}; "
                f"rejected {rejected}")
        records.extend(eligible)
        vectors.extend(directions)
        owners.extend([index] * len(eligible))
        details.append({"anchor_id": anchor["id"], "requested": per_anchor,
                        "candidate_count": len(raw), "eligible_count": len(eligible),
                        "eligible_ids": [row["id"] for row in eligible],
                        "rejected": rejected,
                        "pool_diversity": direction_statistics(directions),
                        "pool_statistics": _example_statistics(eligible)})
    if len({str(row["id"]) for row in records}) != len(records):
        raise ValueError("Candidate IDs must be globally unique")
    return records, np.asarray(vectors), np.asarray(owners), details


def _minimum_distance(distance, indices):
    if len(indices) < 2:
        return None
    sub = distance[np.ix_(indices, indices)]
    return float(sub[np.triu_indices(len(indices), 1)].min())


def _exact_diverse(directions, owners, per_anchor, deadline, proof):
    """Binary-search distance thresholds, then fix the lexicographically first optimum."""
    n = len(owners)
    anchor_count = int(owners.max()) + 1
    distance = np.clip(1.0 - directions @ directions.T, 0.0, 2.0)
    ii, jj = np.triu_indices(n, 1)
    pair_distances = distance[ii, jj]
    levels = np.unique(pair_distances)
    initial = np.concatenate([np.flatnonzero(owners == a)[:per_anchor]
                              for a in range(anchor_count)])
    selected = initial
    quota = coo_matrix((np.ones(n), (owners, np.arange(n))),
                       shape=(anchor_count, n)).tocsr()
    calls = proof["solver_calls"]

    def solve(threshold, lower, upper, phase):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise SelectionNotCertified("Global diversity selection time limit reached", proof)
        mask = pair_distances < threshold
        left, right = ii[mask], jj[mask]
        count = len(left)
        conflicts = coo_matrix(
            (np.ones(2 * count), (np.repeat(np.arange(count), 2),
                                 np.column_stack((left, right)).ravel())),
            shape=(count, n)).tocsr()
        matrix = vstack((quota, conflicts), format="csc")
        constraint = LinearConstraint(
            matrix, np.r_[np.full(anchor_count, per_anchor), np.full(count, -np.inf)],
            np.r_[np.full(anchor_count, per_anchor), np.ones(count)])
        started = time.perf_counter()
        result = milp(c=np.zeros(n), integrality=np.ones(n), bounds=Bounds(lower, upper),
                      constraints=constraint,
                      options={"time_limit": remaining, "mip_rel_gap": 0.0})
        calls.append({"phase": phase, "threshold": float(threshold),
                      "conflict_count": count, "status": int(result.status),
                      "message": str(result.message),
                      "seconds": time.perf_counter() - started})
        if result.x is not None:
            chosen = np.flatnonzero(np.asarray(result.x) > 0.5)
            valid = (len(chosen) == anchor_count * per_anchor
                     and all(np.sum(owners[chosen] == a) == per_anchor
                             for a in range(anchor_count))
                     and np.all(np.asarray(result.x)[lower == 1] > 0.5)
                     and np.all(np.asarray(result.x)[upper == 0] < 0.5))
            if valid:
                # Conflict constraints contain only integers. Verify the actual
                # selected pair distances independently of the solver's tolerance.
                if _minimum_distance(distance, chosen) >= threshold:
                    return chosen
            raise SelectionNotCertified("MILP returned an invalid selection witness", proof)
        if result.status == 2:
            return None
        raise SelectionNotCertified(
            f"MILP did not resolve feasibility: {result.message}", proof)

    if len(initial) < 2 or len(initial) == n:
        optimum = _minimum_distance(distance, initial)
        proof.update(certified_optimal=True, lower_bound=optimum, upper_bound=optimum,
                     next_infeasible_threshold=None, lexicographic_ties_certified=True,
                     certificate="only_one_subset_or_no_pairs")
        return initial

    current = _minimum_distance(distance, selected)
    lo = int(np.searchsorted(levels, current, side="right") - 1)
    hi = len(levels)
    proof.update(lower_bound=current, upper_bound=float(levels[-1]),
                 certified_optimal=False, lexicographic_ties_certified=False)
    while hi - lo > 1:
        middle = (lo + hi) // 2
        witness = solve(levels[middle], np.zeros(n), np.ones(n), "optimality")
        if witness is None:
            hi = middle
        else:
            selected = witness
            current = _minimum_distance(distance, selected)
            lo = int(np.searchsorted(levels, current, side="right") - 1)
        proof.update(lower_bound=float(levels[lo]),
                     upper_bound=float(levels[hi - 1]))
    optimum = float(levels[lo])
    proof.update(certified_optimal=True, lower_bound=optimum, upper_bound=optimum,
                 next_infeasible_threshold=float(levels[hi]) if hi < len(levels) else None,
                 certificate="adjacent_finite_distance_thresholds")

    # MILP witnesses can differ among equally optimal subsets. Fix variables in
    # anchor/input order and candidate-ID order to define a unique canonical set.
    lower, upper = np.zeros(n), np.ones(n)
    fixed_per_anchor = np.zeros(anchor_count, dtype=int)
    for index in range(n):
        anchor_index = owners[index]
        if fixed_per_anchor[anchor_index] == per_anchor:
            upper[index] = 0
            continue
        if index not in selected:
            trial = lower.copy()
            trial[index] = 1
            witness = solve(optimum, trial, upper, "lexicographic_tie_break")
            if witness is None:
                upper[index] = 0
                continue
            selected = witness
        lower[index] = 1
        fixed_per_anchor[anchor_index] += 1
    chosen = np.flatnonzero(lower == 1)
    if _minimum_distance(distance, chosen) != optimum:
        raise SelectionNotCertified("Canonical witness did not preserve the optimum", proof)
    proof["lexicographic_ties_certified"] = True
    return chosen


def select_global_candidates(anchors, pools, method, per_anchor=3,
                             require_teacher_flip=False, time_limit=60.0):
    """Return selected CFEs and their finite-pool optimality audit.

    Originals themselves are not returned. Nominal-label assignment remains the
    caller's responsibility, matching ``build_condition``. Input anchor order is
    preserved; candidate-ID order determines exact ties and returned row order.
    A timeout or unresolved solver result raises ``SelectionNotCertified`` rather
    than returning an approximate subset for downstream training.
    """
    if method not in {"global_diverse", "global_boundary"}:
        raise ValueError("method must be global_diverse or global_boundary")
    if not anchors or len({a["id"] for a in anchors}) != len(anchors):
        raise ValueError("Distinct, nonempty anchors are required")
    if isinstance(per_anchor, bool) or not isinstance(per_anchor, int) or per_anchor < 1:
        raise ValueError("per_anchor must be a positive integer")
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and positive")
    started = time.perf_counter()
    records, directions, owners, per_anchor_details = _prepare(
        anchors, pools, per_anchor, require_teacher_flip)
    margins = np.asarray([_margin(row) for row in records])
    fingerprint_payload = {"anchors": [{"id": a["id"], "text": a["text"],
                                        "representation": a["representation"]} for a in anchors],
                           "candidates": [{"id": r["id"], "text": r["text"],
                                           "anchor": anchors[int(owner)]["id"],
                                           "direction": direction.tolist(),
                                           "teacher_logits": r["teacher_logits"],
                                           "teacher_prediction": r.get("teacher_prediction"),
                                           "requested_label": r.get("requested_label"),
                                           "label": r.get("label")}
                                          for r, owner, direction in zip(records, owners, directions)]}
    pool_sha256 = hashlib.sha256(json.dumps(
        fingerprint_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    proof = {"solver_calls": [], "certified_optimal": False,
             "numeric_scope": "float64 cached representations/logits; integer MILP conflicts",
             "time_limit_seconds": float(time_limit)}
    if method == "global_boundary":
        chosen = np.asarray(sorted(index for a in range(len(anchors))
                                   for index in sorted(np.flatnonzero(owners == a),
                                                       key=lambda i: (margins[i], str(records[i]["id"])))[:per_anchor]))
        objective = float(margins[chosen].sum())
        proof.update(certified_optimal=True, lexicographic_ties_certified=True,
                     lower_bound=objective, upper_bound=objective,
                     certificate="additive_objective_separable_under_per_anchor_quotas")
        objective_name = "minimize_sum_teacher_top_two_logit_gaps"
    else:
        chosen = _exact_diverse(directions, owners, per_anchor, started + time_limit, proof)
        objective = proof["lower_bound"]
        objective_name = "maximize_minimum_cosine_distance_all_selected_own_anchor_directions"
    chosen = np.sort(chosen)
    selected = [records[i] for i in chosen]
    for a, detail in enumerate(per_anchor_details):
        indices = chosen[owners[chosen] == a]
        detail.update(selected_ids=[records[i]["id"] for i in indices],
                      selected_diversity=direction_statistics(directions[indices]),
                      selected_statistics=_example_statistics([records[i] for i in indices]),
                      selected_logit_gaps=[float(margins[i]) for i in indices])
    metadata = {"schema_version": 1, "method": method, "objective_name": objective_name,
                "objective_value": objective, "certified_optimal": proof["certified_optimal"],
                "require_teacher_flip": bool(require_teacher_flip), "per_anchor": per_anchor_details,
                "per_anchor_quota": per_anchor, "original_count": len(anchors),
                "eligible_count": len(records), "selected_count": len(selected),
                "eligible_ids": [r["id"] for r in records], "selected_ids": [r["id"] for r in selected],
                "pool_sha256": pool_sha256, "proof": proof,
                "tie_break": "lexicographic selected indices in anchor order then candidate ID order",
                "selected_diversity": direction_statistics(directions[chosen]),
                "pool_diversity": direction_statistics(directions),
                "selected_statistics": _example_statistics(selected),
                "pool_statistics": _example_statistics(records),
                "mean_selected_logit_gap": float(margins[chosen].mean()),
                "mean_pool_logit_gap": float(margins.mean()),
                "selection_seconds": time.perf_counter() - started,
                "solver_seconds": float(sum(call["seconds"] for call in proof["solver_calls"]))}
    metadata.update(metadata["selected_diversity"])
    metadata.update(metadata["selected_statistics"])
    return selected, metadata
