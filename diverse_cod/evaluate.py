"""Metrics on fixed held-out predictions; no model or checkpoint selection."""
from __future__ import annotations


def classification_metrics(labels, predictions, teacher_predictions=None) -> dict:
    labels, predictions = list(labels), list(predictions)
    if not labels or len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have equal, nonzero lengths")
    if any(value not in (0, 1) for value in labels + predictions):
        raise ValueError("Expected binary class IDs 0 and 1")
    correct = sum(y == p for y, p in zip(labels, predictions))
    f1 = []
    for label in (0, 1):
        tp = sum(y == label and p == label for y, p in zip(labels, predictions))
        fp = sum(y != label and p == label for y, p in zip(labels, predictions))
        fn = sum(y == label and p != label for y, p in zip(labels, predictions))
        denominator = 2 * tp + fp + fn
        f1.append(2 * tp / denominator if denominator else 0.0)
    agreement = None
    if teacher_predictions is not None:
        teacher_predictions = list(teacher_predictions)
        if len(teacher_predictions) != len(labels):
            raise ValueError("Teacher predictions must correspond to every evaluation example")
        if any(value not in (0, 1) for value in teacher_predictions):
            raise ValueError("Expected binary teacher predictions")
        agreement = sum(p == t for p, t in zip(predictions, teacher_predictions)) / len(labels)
    return {"accuracy": correct / len(labels), "macro_f1": sum(f1) / 2,
            "agreement": agreement, "n_eval": len(labels)}
