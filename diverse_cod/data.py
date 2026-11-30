"""Leakage-resistant labeled splits and balanced, nested anchor sampling.

Only public training labels are used to stratify development and anchor sets.
SST-2's public validation set is the final labeled evaluation set; GLUE's hidden
label test split is never used for training, selection, or evaluation. IMDB's official test set is final evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import random
import re
import unicodedata

SCHEMA_VERSION = 2


def normalize_text(text: str) -> str:
    """Comparison key only: NFC, HTML unescape, whitespace collapse, casefold."""
    return " ".join(unicodedata.normalize("NFC", html.unescape(text)).split()).casefold()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def assert_disjoint(splits: dict[str, list[dict]]) -> None:
    """Check both normalized text and source IDs across all prepared splits."""
    seen_text, seen_ids = {}, {}
    for split, records in splits.items():
        for record in records:
            key = normalize_text(record["text"])
            if not key:
                raise ValueError(f"Empty example in {split}: {record['id']}")
            if key in seen_text:
                raise ValueError(f"Duplicate text in {seen_text[key]} and {split}")
            if record["id"] in seen_ids:
                raise ValueError(f"Duplicate ID in {seen_ids[record['id']]} and {split}")
            seen_text[key], seen_ids[record["id"]] = split, split
            if not isinstance(record["label"], int) or record["label"] < 0:
                raise ValueError("Labels must be nonnegative integer class IDs")


def deduplicate_splits(splits: dict[str, list[dict]]) -> tuple[dict, dict]:
    """Retain first text occurrence in priority order eval, dev, train.

    No evaluation labels are consulted. Exact normalized text matches are removed;
    semantic near-duplicates and related SST phrase fragments are not detected.
    """
    seen = set()
    cleaned, removed = {}, {}
    for split in ("eval", "dev", "train"):
        cleaned[split], removed[split] = [], {"empty": 0, "duplicate": 0}
        for record in splits[split]:
            key = normalize_text(record["text"])
            reason = "empty" if not key else "duplicate" if key in seen else None
            if reason:
                removed[split][reason] += 1
                continue
            seen.add(key)
            cleaned[split].append(dict(record))
    cleaned = {name: cleaned[name] for name in ("train", "dev", "eval")}
    assert_disjoint(cleaned)
    return cleaned, removed


def split_training(records: list[dict], seed: int = 1729, dev_size: int = 1000,
                   dev_sampling: str = 'proportional') -> tuple[list, list]:
    """Select development records using the study's explicitly versioned allocation."""
    if dev_size < 0:
        raise ValueError("dev_size must be nonnegative")
    if dev_sampling not in ('balanced', 'proportional'):
        raise ValueError('dev_sampling must be balanced or proportional')
    labels = sorted({r["label"] for r in records})
    if labels != list(range(len(labels))) or len(labels) < 2:
        raise ValueError("Training labels must be contiguous class IDs starting at zero")
    by_label = {label: sorted((r for r in records if r["label"] == label), key=lambda r: r["id"])
                for label in labels}
    rng = random.Random(seed)
    train, dev = [], []
    if dev_sampling == 'balanced':
        if labels != [0, 1] or dev_size % 2:
            raise ValueError('Historical balanced sampling requires binary labels and an even dev_size')
        # Original primary sampler (9b38edd): equal class counts, followed by
        # the same sequential seeded shuffles and sorted output as below.
        allocations = {label: dev_size // 2 for label in labels}
    else:
        raw_counts = {label: dev_size * len(by_label[label]) / len(records) for label in labels}
        allocations = {label: int(raw_counts[label]) for label in labels}
        remainder = dev_size - sum(allocations.values())
        order = sorted(labels, key=lambda value: (-(raw_counts[value] - allocations[value]), value))
        for label in order[:remainder]:
            allocations[label] += 1
    for label in labels:
        pool = by_label[label]
        count = allocations[label]
        if len(pool) <= count:
            raise ValueError("Insufficient examples for disjoint development and training sets")
        rng.shuffle(pool)
        dev.extend(pool[:count])
        train.extend(pool[count:])
    return sorted(train, key=lambda r: r["id"]), sorted(dev, key=lambda r: r["id"])


def nested_anchors(records: list[dict], seed: int, max_count: int = 64) -> list[dict]:
    """Return a seeded class-interleaved ordering with prefix imbalance at most one."""
    if max_count <= 0:
        raise ValueError("max_count must be positive")
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Anchor source IDs must be unique")
    labels = sorted({r["label"] for r in records})
    if labels != list(range(len(labels))) or len(labels) < 2:
        raise ValueError("Anchor labels must be contiguous class IDs starting at zero")
    rng = random.Random(seed)
    pools = []
    quotient, remainder = divmod(max_count, len(labels))
    for offset, label in enumerate(labels):
        pool = sorted((r for r in records if r["label"] == label), key=lambda r: r["id"])
        needed = quotient + (offset < remainder)
        if len(pool) < needed:
            raise ValueError(f"Need {needed} distinct anchors of class {label}")
        rng.shuffle(pool)
        pools.append(pool[:needed])
    return [dict(pools[offset % len(pools)][offset // len(pools)]) for offset in range(max_count)]


def prepare_data(dataset: str, output_dir: str | Path, seed: int = 1729,
                 dev_size: int = 1000, revision: str | None = None,
                 dev_sampling: str = 'proportional') -> dict[str, list[dict]]:
    """Download public data once and cache prepared records with provenance.

    IMDB HTML line break tags become spaces. Paper-style character filters keep
    IMDB <=300, Amazon <=60, and Yelp <=250 characters; model token truncation
    is a separate configured step.
    A cache created with another split seed/revision is rejected, never reused.
    """
    supported = ("sst2", "cola", "imdb", "sentiment140", "amazon", "yelp",
                 "ag_news", "emotion", "trec")
    if dataset not in supported:
        raise ValueError(f"dataset must be one of {supported}")
    if dev_sampling not in ('balanced', 'proportional'):
        raise ValueError('dev_sampling must be balanced or proportional')
    folder = Path(output_dir) / dataset
    data_path, manifest_path = folder / "splits.json", folder / "manifest.json"
    parameters = {"schema_version": SCHEMA_VERSION, "dataset": dataset,
                  "split_seed": seed, "dev_size": dev_size, "requested_revision": revision,
                  "dev_sampling": dev_sampling}
    if data_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        cached_parameters = dict(manifest['parameters'])
        # Historical manifests requested a mutable head but recorded its exact
        # resolved SHA. A newly explicit pin may reuse that identical dataset.
        if revision and revision == manifest.get('source_revision'):
            cached_parameters['requested_revision'] = revision
        if cached_parameters != parameters:
            raise ValueError(f"Data cache configuration mismatch at {folder}; use a new output directory")
        splits = json.loads(data_path.read_text())
        if _digest(splits) != manifest["splits_sha256"]:
            raise ValueError(f"Data cache checksum mismatch at {data_path}")
        assert_disjoint(splits)
        return splits

    from datasets import load_dataset
    sources = {
        "sst2": ("nyu-mll/glue", "sst2"),
        "cola": ("nyu-mll/glue", "cola"),
        "imdb": ("stanfordnlp/imdb", None),
        "sentiment140": ("stanfordnlp/sentiment140", None),
        "amazon": ("fancyzhx/amazon_polarity", None),
        "yelp": ("Yelp/yelp_review_full", None),
        "ag_news": ("fancyzhx/ag_news", None),
        "emotion": ("dair-ai/emotion", "split"),
        "trec": ("lukasgarbas/trec", None),
    }
    source, subset = sources[dataset]
    # Resolve the mutable Hub revision before downloading and record its commit.
    from huggingface_hub import HfApi
    requested_source_revision = revision or ("refs/pr/6" if dataset == "sentiment140" else None)
    if requested_source_revision and re.fullmatch(r'[0-9a-f]{40}', requested_source_revision):
        resolved_revision = requested_source_revision
    else:
        resolved_revision = HfApi().dataset_info(source, revision=requested_source_revision).sha
    kwargs = {"revision": resolved_revision}
    # Request only labeled splits. A datasets builder may internally materialize
    # other splits, but no GLUE test or IMDB unsupervised records are accessed.
    source_train = load_dataset(source, subset, split="train", **kwargs)
    eval_split = "validation" if dataset in ("sst2", "cola") else "test"
    source_eval = load_dataset(source, subset, split=eval_split, **kwargs)
    source_dev = load_dataset(source, subset, split="validation", **kwargs) if dataset == "emotion" else None
    if dataset == "trec":
        from datasets import concatenate_datasets
        source_train = concatenate_datasets([
            source_train, load_dataset(source, subset, split="validation", **kwargs)])

    def convert(rows, split):
        records = []
        for index, row in enumerate(rows):
            if dataset in ("sst2", "cola"):
                text = row["sentence"]
            elif dataset == "amazon":
                text = row["content"]
            else:
                text = row["text"]
            if dataset == "imdb":
                text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
            label_field = "coarse_label" if dataset == "trec" else "sentiment" if dataset == "sentiment140" else "label"
            label = row[label_field]
            if dataset == "trec":
                label = ["ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM"].index(label)
            elif dataset == "sentiment140":
                label = {0: 0, 4: 1}.get(int(label), -1)
            elif dataset == "yelp":
                label = 0 if int(label) in (0, 1) else 1 if int(label) in (3, 4) else -1
            if label < 0:
                continue
            if dataset == "imdb" and len(text) > 300:
                continue
            if dataset == "amazon" and len(text) > 60:
                continue
            if dataset == "yelp" and len(text) > 250:
                continue
            records.append({"id": f"{dataset}:{split}:{index}", "text": text,
                            "label": int(label), "source_split": split})
        return records

    if source_dev is None:
        train, dev = split_training(convert(source_train, "train"), seed, dev_size, dev_sampling)
    else:
        train, dev = convert(source_train, "train"), convert(source_dev, "validation")
    raw = {"train": train, "dev": dev, "eval": convert(source_eval, eval_split)}
    splits, removed = deduplicate_splits(raw)
    manifest = {"parameters": parameters, "source": source, "subset": subset, "source_revision": resolved_revision,
                "source_fingerprints": {"train": source_train._fingerprint, "dev": getattr(source_dev, "_fingerprint", None), "eval": source_eval._fingerprint},
                "source_dataset_version": str(source_train.info.version),
                "eval_source_split": eval_split,
                "development_sampling": 'official validation' if source_dev is not None else dev_sampling,
                "preprocessing": "Dataset-specific paper filters; IMDB br tags to spaces; normalized-text dedup eval > dev > train",
                "deduplication_limit": "Exact normalized text only; related SST phrase fragments may remain",
                "removed": removed, "counts_before": {k: len(v) for k, v in raw.items()},
                "counts_after": {k: len(v) for k, v in splits.items()},
                "label_counts": {k: dict(Counter(r["label"] for r in v)) for k, v in splits.items()},
                "split_hashes": {k: _digest(v) for k, v in splits.items()}, "splits_sha256": _digest(splits)}
    _write_json(data_path, splits)
    _write_json(manifest_path, manifest)
    return splits


def condition_specs(k: int = 32) -> list[dict]:
    """Six fixed-total-budget conditions plus three real-only anchor controls."""
    if k < 8 or k % 8:
        raise ValueError("k must be a positive multiple of eight")
    specs = [{"name": "kd", "original_count": k, "cfe_per_anchor": 0, "total_count": k, "method": None},
             {"name": "cod", "original_count": k // 2, "cfe_per_anchor": 1, "total_count": k, "method": "random"}]
    for fraction, count in ((4, 3), (8, 7)):
        n = k // fraction
        for method in ("random", "diverse"):
            specs.append({"name": f"{method}_{n}", "original_count": n, "cfe_per_anchor": count,
                          "total_count": k, "method": method})
    for fraction in (2, 4, 8):
        n = k // fraction
        specs.append({"name": f"real_{n}", "original_count": n, "cfe_per_anchor": 0,
                      "total_count": n, "method": None})
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["sst2", "cola", "imdb", "sentiment140", "amazon", "yelp",
                                                    "ag_news", "emotion", "trec"], required=True)
    parser.add_argument("--output-dir", default="artifacts/data")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument('--dev-sampling', choices=['balanced', 'proportional'], default='proportional')
    args = parser.parse_args()
    splits = prepare_data(args.dataset, args.output_dir, args.seed, dev_sampling=args.dev_sampling)
    print(json.dumps({k: len(v) for k, v in splits.items()}))


if __name__ == "__main__":
    main()
