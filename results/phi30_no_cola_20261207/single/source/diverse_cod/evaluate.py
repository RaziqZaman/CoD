"""Metrics on fixed held-out predictions; no model or checkpoint selection."""
from __future__ import annotations


def classification_metrics(labels, predictions, teacher_predictions=None) -> dict:
    labels, predictions = list(labels), list(predictions)
    if not labels or len(labels) != len(predictions):
        raise ValueError("Labels and predictions must have equal, nonzero lengths")
    classes = sorted(set(labels) | set(predictions))
    if not classes or classes[0] < 0 or any(not isinstance(value, int) for value in labels + predictions):
        raise ValueError("Expected nonnegative integer class IDs")
    # Preserve the historical binary convention when a tiny fixture/evaluation
    # happens to contain only class zero; multiclass labels expand this naturally.
    n_classes = max(2, max(classes) + 1)
    correct = sum(y == p for y, p in zip(labels, predictions))
    f1 = []
    for label in range(n_classes):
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
        if any(not isinstance(value, int) or value < 0 for value in teacher_predictions):
            raise ValueError("Expected nonnegative integer teacher predictions")
        agreement = sum(p == t for p, t in zip(predictions, teacher_predictions)) / len(labels)
    return {"accuracy": correct / len(labels), "macro_f1": sum(f1) / n_classes,
            "agreement": agreement, "n_eval": len(labels)}
