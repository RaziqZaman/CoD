"""Teacher prediction, representation caching and auditable CFE validation.

Representations are masked means of the final encoder hidden layer, excluding
padding and special tokens. Classifier logits remain the model's normal output;
the pooled representations are used only for directional selection.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from .generate import _atomic_json, _hash, quality_failure

POOLING = "last_hidden_layer_masked_mean_excluding_special_and_padding"


def _normalized(text):
    return " ".join(text.casefold().split())


class TeacherScorer:
    """A trained classifier whose logits are reordered to dataset class IDs.

    `teacher_label_order` lists the dataset label for each model logit. Its default
    [0,1] is explicit in the metadata; incompatible semantic config labels fail.
    Cache entries are keyed by text, resolved model revision and all inference
    settings, never by a label. Use as a context manager to release GPU memory.
    """
    def __init__(self, teacher_id, config=None, cache_dir=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.config = dict(config or {})
        self.teacher_id = str(teacher_id)
        configured_label_order = self.config.get("teacher_label_order")
        if not torch.cuda.is_available():
            raise RuntimeError("Teacher scoring requires the requested CUDA GPU")
        self.max_length = int(self.config.get("max_length", 256))
        self.batch_size = int(self.config.get("teacher_batch_size", 16))
        self.root = Path(cache_dir or self.config.get("teacher_cache_dir", "artifacts/diverse_cod/teacher_cache"))
        self.root.mkdir(parents=True, exist_ok=True)
        requested_revision = self.config.get("teacher_revision", "main")
        settings = {"teacher": self.teacher_id, "revision": requested_revision, "max_length": self.max_length,
                    "label_order": configured_label_order, "pooling": POOLING, "precision": "bf16_autocast"}
        # The checkpoint contents identify a locally fine-tuned model, preventing
        # stale caches after a retrain at the same path.
        local = Path(self.teacher_id)
        if local.is_dir():
            settings["local_files"] = {str(p.name): {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                for pattern in ("*.json", "*.safetensors", "*.bin") for p in sorted(local.glob(pattern))}
        self.cache = self.root / _hash(settings)[:20]
        self.cache.mkdir(exist_ok=True)
        self.manifest_path = self.cache / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {"settings": settings, "runs": []}
        revision = self.manifest.get("resolved_revision", requested_revision)
        self.tokenizer = AutoTokenizer.from_pretrained(self.teacher_id, revision=revision, use_fast=False)
        self.model, loading = AutoModelForSequenceClassification.from_pretrained(self.teacher_id, revision=revision, output_loading_info=True)
        missing = loading.get("missing_keys", [])
        if any(any(part in key for part in ("classifier", "pooler")) for key in missing):
            raise ValueError(f"Teacher classifier would be randomly initialized; missing keys: {missing}")
        num_labels = int(self.model.config.num_labels)
        if num_labels < 2:
            raise ValueError("A fine-tuned classification teacher with at least two classes is required")
        self.label_order = list(configured_label_order if configured_label_order is not None else range(num_labels))
        if sorted(self.label_order) != list(range(num_labels)):
            raise ValueError("teacher_label_order must be a permutation of all dataset class IDs")
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        known = {"negative": 0, "neg": 0, "positive": 1, "pos": 1}
        if num_labels == 2:
            for index, name in id2label.items():
                if name in known and known[name] != self.label_order[index]:
                    raise ValueError(f"teacher_label_order conflicts with id2label: {id2label}")
        self.model.to("cuda").eval()
        self.manifest.update({"resolved_revision": getattr(self.model.config, "_commit_hash", None) or revision,
            "id2label": self.model.config.id2label, "loading_missing_keys": missing,
            "device": torch.cuda.get_device_name(0), "label_order": self.label_order,
            "pooling": POOLING})
        _atomic_json(self.manifest_path, self.manifest)

    def score(self, records, include_representation=True):
        import torch

        if not records:
            return []
        if self.model is None:
            raise RuntimeError("TeacherScorer is already closed")
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        outputs = [None] * len(records)
        missing = []
        for index, record in enumerate(records):
            key = hashlib.sha256(record["text"].encode()).hexdigest()
            path = self.cache / (key + (".repr.json" if include_representation else ".logits.json"))
            fallback = self.cache / (key + ".repr.json")
            if path.exists() or (not include_representation and fallback.exists()):
                cached = json.loads((path if path.exists() else fallback).read_text())
                if not include_representation:
                    cached.pop("representation", None)
                outputs[index] = {**record, **cached}
            else:
                missing.append((index, record, path))
        for start in range(0, len(missing), self.batch_size):
            chunk = missing[start:start + self.batch_size]
            encoded = self.tokenizer([record["text"] for _, record, _ in chunk], padding=True,
                truncation=True, max_length=self.max_length, return_tensors="pt", return_special_tokens_mask=True)
            special = encoded.pop("special_tokens_mask").to("cuda")
            encoded = {key: value.to("cuda") for key, value in encoded.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                result = self.model(**encoded, output_hidden_states=include_representation)
            logits = result.logits.float()[:, [self.label_order.index(label) for label in range(len(self.label_order))]]
            probs = logits.softmax(dim=-1)
            predictions = probs.argmax(dim=-1)
            if include_representation:
                mask = (encoded["attention_mask"].bool() & ~special.bool()).unsqueeze(-1)
                denominator = mask.sum(dim=1).clamp_min(1)
                representation = (result.hidden_states[-1].float() * mask).sum(dim=1) / denominator
                if not torch.isfinite(representation).all():
                    raise FloatingPointError("Nonfinite teacher representations")
                representations = representation.cpu().tolist()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite teacher logits")
            logits, probs, predictions = logits.cpu().tolist(), probs.cpu().tolist(), predictions.cpu().tolist()
            for local, (index, record, path) in enumerate(chunk):
                cached = {"teacher_prediction": predictions[local], "teacher_probs": probs[local],
                    "teacher_logits": logits[local], "teacher_model": self.teacher_id,
                    "teacher_revision": self.manifest["resolved_revision"],
                    "teacher_label_order": self.label_order, "teacher_max_length": self.max_length}
                if include_representation:
                    cached.update({"representation": representations[local], "representation_pooling": POOLING})
                _atomic_json(path, cached)
                outputs[index] = {**record, **cached}
            if len(missing) > 128:
                print(json.dumps({"stage": "teacher_scoring", "completed": min(start + self.batch_size, len(missing)), "total": len(missing), "representations": include_representation}), flush=True)
        torch.cuda.synchronize()
        self.manifest["runs"].append({"examples_requested": len(records), "examples_inferred": len(missing),
            "include_representation": include_representation, "seconds": time.perf_counter() - started,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30})
        _atomic_json(self.manifest_path, self.manifest)
        return outputs

    def close(self):
        import torch
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def annotate_candidate(anchor, candidate):
    """Pure validation step for already scored text; also used by integrity tests."""
    from rapidfuzz.distance import Levenshtein

    record = dict(candidate)
    failure = quality_failure(anchor["text"], record["text"])
    predicted = record.get("teacher_prediction")
    if failure is None and predicted is None:
        failure = "not_scored"
    if failure is None and int(predicted) == int(anchor["teacher_prediction"]):
        failure = "teacher_nonflip"
    if failure is None and record.get("requested_label") is not None and int(predicted) != int(record["requested_label"]):
        failure = "wrong_target_class"
    distance = int(Levenshtein.distance(anchor["text"], record["text"]))
    record.update({"anchor_id": str(anchor["id"]), "original_label": int(anchor["label"]),
        "original_teacher_prediction": int(anchor["teacher_prediction"]),
        "original_teacher_probs": anchor["teacher_probs"],
        "valid": failure is None, "rejection_reason": failure,
        "edit_distance": distance, "normalized_edit_distance": distance / max(1, len(anchor["text"]), len(record["text"])),
        "edit_distance_unit": "character_levenshtein",
        "label": int(predicted) if predicted is not None else None})
    return record


def validate_candidates(anchors, pools, teacher_id, output_dir, config):
    """Score, annotate and export all attempts without dropping failed examples."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    by_id = {str(anchor["id"]): anchor for anchor in anchors}
    candidates = []
    seen = {}
    pre_failures = {}
    # Deduplication is per anchor; per-condition global uniqueness is checked by
    # the experiment builder because different anchors can share valid rewrites.
    for aid, pool in pools.items():
        if aid not in by_id:
            raise ValueError(f"Candidate pool has unknown anchor: {aid}")
        seen[aid] = {_normalized(by_id[aid]["text"])}
        for candidate in pool:
            if str(candidate.get("anchor_id", aid)) != aid:
                raise ValueError("Candidate anchor_id does not match pool")
            failure = quality_failure(by_id[aid]["text"], candidate["text"])
            normalized = _normalized(candidate["text"])
            if failure is None and normalized in seen[aid]:
                failure = "duplicate_text"
            seen[aid].add(normalized)
            if candidate.get("generation_metadata", {}).get("hit_token_limit"):
                failure = failure or "generation_token_limit"
            if candidate.get("generation_metadata", {}).get("input_truncated"):
                failure = failure or "generation_input_truncated"
            if failure:
                pre_failures[candidate["id"]] = failure
            else:
                candidates.append(candidate)
    scored = {}
    if candidates or any("representation" not in anchor for anchor in anchors):
        with TeacherScorer(teacher_id, config, cache_dir=config.get("teacher_cache_dir", root / "teacher_cache")) as scorer:
            if any("representation" not in anchor for anchor in anchors):
                by_id = {str(anchor["id"]): anchor for anchor in scorer.score(anchors)}
            scored = {record["id"]: record for record in scorer.score(candidates)}
    validated = {}
    for aid, pool in pools.items():
        validated[aid] = []
        for candidate in pool:
            record = annotate_candidate(by_id[aid], scored.get(candidate["id"], candidate))
            if candidate["id"] in pre_failures:
                record.update(valid=False, rejection_reason=pre_failures[candidate["id"]])
            validated[aid].append(record)
    total = sum(map(len, validated.values()))
    valid = sum(row["valid"] for pool in validated.values() for row in pool)
    failures = Counter(row["rejection_reason"] for pool in validated.values() for row in pool if not row["valid"])
    summary = {"generated_attempts": total, "valid_unique_teacher_flips": valid,
        "validity_rate": valid / total if total else None, "rejection_counts": dict(failures),
        "per_anchor": {aid: {"attempts": len(pool), "valid": sum(row["valid"] for row in pool)} for aid, pool in validated.items()},
        "quality_limit": "Surface heuristics and teacher flips do not establish semantic preservation or human sentiment correctness.",
        "representation_pooling": POOLING}
    _atomic_json(root / "validation_summary.json", summary)
    _atomic_json(root / "validated_pools.json", validated)
    # Human-auditable export deliberately omits the large representation vectors.
    audit = [{key: value for key, value in {"original_text": by_id[aid]["text"], **row}.items() if key != "representation"}
        for aid, pool in validated.items() for row in pool]
    _atomic_json(root / "qualitative_audit.json", audit)
    import csv
    with (root / "qualitative_audit.csv").open("w", newline="") as handle:
        fields = ["anchor_id", "id", "original_text", "text", "original_label", "original_teacher_prediction", "teacher_prediction", "valid", "rejection_reason", "edit_distance", "normalized_edit_distance"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(audit)
    return validated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", required=True)
    parser.add_argument("--pools", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    validate_candidates(json.loads(Path(args.anchors).read_text()), json.loads(Path(args.pools).read_text()),
        args.teacher, args.output_dir, json.loads(Path(args.config).read_text()))


if __name__ == "__main__":
    main()
