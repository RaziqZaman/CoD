"""Shared eligibility filtering and deterministic directional CFE selection.

Representations are supplied by the validated teacher cache. Unit perturbation
vectors are h(x') - h(x). Cosine distance is monotonic in angular separation,
so maximizing minimum cosine distance performs max-min angular selection.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import random
import numpy as np

from .data import normalize_text


class InsufficientCandidates(ValueError):
    """The eligible pool cannot satisfy a requested distinct-example budget."""


def _pool(anchor: dict, candidates: list[dict], tolerance: float = 1e-8,
          require_teacher_flip: bool = True):
    base = np.asarray(anchor["representation"], dtype=np.float64)
    if base.ndim != 1 or not len(base) or not np.isfinite(base).all():
        raise ValueError("Anchor representation must be a finite nonempty vector")
    if not isinstance(anchor["teacher_prediction"], int) or anchor["teacher_prediction"] < 0:
        raise ValueError("Nonnegative integer teacher prediction required")
    original = normalize_text(anchor["text"])
    accepted, directions, rejected = [], [], Counter()
    seen_text, seen_ids = set(), set()
    for candidate in sorted(candidates, key=lambda row: str(row["id"])):
        reason = None
        key = normalize_text(candidate["text"])
        prediction = candidate.get("teacher_prediction")
        nominal_teacher_failure = candidate.get("rejection_reason") in {
            "teacher_nonflip", "wrong_target_class"}
        if candidate.get("valid") is False and not (
                not require_teacher_flip and nominal_teacher_failure):
            reason = "validation_failure"
        elif require_teacher_flip and (
                not isinstance(prediction, int) or prediction < 0 or
                prediction == anchor["teacher_prediction"]):
            reason = "not_teacher_flip"
        elif require_teacher_flip and candidate.get("label", prediction) != prediction:
            reason = "label_prediction_mismatch"
        elif not key:
            reason = "empty"
        elif key == original:
            reason = "unchanged"
        elif key in seen_text:
            reason = "duplicate_text"
        elif candidate["id"] in seen_ids:
            reason = "duplicate_id"
        if reason is None:
            vector = np.asarray(candidate.get("representation", []), dtype=np.float64)
            if vector.shape != base.shape or not np.isfinite(vector).all():
                reason = "invalid_representation"
            else:
                delta = vector - base
                norm = float(np.linalg.norm(delta))
                if norm <= tolerance:
                    reason = "zero_norm"
                else:
                    direction = delta / norm
                    if directions and np.max(np.asarray(directions) @ direction) >= 1 - tolerance:
                        reason = "duplicate_direction"
        if reason:
            rejected[reason] += 1
            continue
        accepted.append(candidate)
        directions.append(direction)
        seen_text.add(key)
        seen_ids.add(candidate["id"])
    matrix = np.asarray(directions, dtype=np.float64).reshape(len(directions), len(base))
    return accepted, matrix, dict(rejected)


def eligible_pool(anchor: dict, candidates: list[dict],
                  require_teacher_flip: bool = True) -> list[dict]:
    """Return the one common pool used by both random and diverse methods."""
    return _pool(anchor, candidates, require_teacher_flip=require_teacher_flip)[0]


def direction_statistics(directions) -> dict:
    directions = np.asarray(directions, dtype=np.float64)
    if len(directions) < 2:
        return {"mean_cosine_distance": None, "min_cosine_distance": None,
                "mean_angle_degrees": None, "min_angle_degrees": None,
                "mean_pairwise_angle": None, "min_pairwise_angle": None}
    similarity = np.clip(directions @ directions.T, -1.0, 1.0)
    cosine = similarity[np.triu_indices(len(directions), k=1)]
    angles = np.degrees(np.arccos(cosine))
    return {"mean_cosine_distance": float(np.mean(1 - cosine)),
            "min_cosine_distance": float(np.min(1 - cosine)),
            "mean_angle_degrees": float(np.mean(angles)),
            "min_angle_degrees": float(np.min(angles)),
            "mean_pairwise_angle": float(np.mean(np.arccos(cosine))),
            "min_pairwise_angle": float(np.min(np.arccos(cosine)))}


def _example_statistics(records: list[dict]) -> dict:
    result = {}
    for field in ("edit_distance", "normalized_edit_distance"):
        values = [float(r[field]) for r in records if r.get(field) is not None]
        result[f"mean_{field}"] = float(np.mean(values)) if values else None
    confidence = [max(r["teacher_probs"]) for r in records if r.get("teacher_probs") is not None]
    result["mean_teacher_confidence"] = float(np.mean(confidence)) if confidence else None
    return result


def select_candidates(anchor: dict, candidates: list[dict], n: int,
                      method: str = "diverse", seed: int = 0,
                      require_teacher_flip: bool = True) -> tuple[list[dict], dict]:
    """Select without replacement, with stable ID ties and explicit infeasibility.

    Greedy starts at the lexicographically first eligible ID. At every next step,
    choose the direction maximizing its minimum distance to the selected set.
    Both methods see identical sorted, filtered pools. No confidence or edit-size
    criterion influences eligibility beyond upstream quality control.
    """
    if n < 0:
        raise ValueError("n must be nonnegative")
    if method not in ("random", "diverse"):
        raise ValueError("method must be random or diverse")
    pool, directions, rejected = _pool(
        anchor, candidates, require_teacher_flip=require_teacher_flip)
    if len(pool) < n:
        raise InsufficientCandidates(f"Anchor {anchor['id']}: requested {n}, eligible {len(pool)}; rejected {rejected}")
    if method == "random":
        indices = random.Random(seed).sample(range(len(pool)), n)
    else:
        indices = [0] if n else []
        if n > 1:
            similarities = np.clip(directions @ directions.T, -1.0, 1.0)
            while len(indices) < n:
                score = np.min(1 - similarities[:, indices], axis=1)
                score[indices] = -np.inf
                # np.argmax returns the first maximum in stable ID order.
                indices.append(int(np.argmax(score)))
    selected = [pool[index] for index in indices]
    pool_ids = [row["id"] for row in pool]
    metadata = {"anchor_id": anchor["id"], "method": method, "seed": seed,
                "requested": n, "candidate_count": len(candidates), "eligible_count": len(pool),
                "eligible_ids": pool_ids,
                "pool_sha256": hashlib.sha256(json.dumps(pool_ids).encode()).hexdigest(),
                "selected_ids": [row["id"] for row in selected], "rejected": rejected,
                "pool_diversity": direction_statistics(directions),
                "selected_diversity": direction_statistics(directions[indices]),
                "pool_statistics": _example_statistics(pool), "selected_statistics": _example_statistics(selected)}
    metadata.update(metadata["selected_diversity"])
    metadata.update(metadata["selected_statistics"])
    metadata["candidate_pool_size"] = len(pool)
    metadata["candidate_validity_rate"] = (sum(
        row.get("valid") is not False and isinstance(row.get("teacher_prediction"), int)
        and row["teacher_prediction"] >= 0
        and row["teacher_prediction"] != anchor["teacher_prediction"]
        for row in candidates) / len(candidates)) if candidates else None
    return selected, metadata
