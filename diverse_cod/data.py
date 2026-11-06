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

SCHEMA_VERSION = 1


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
            if record["label"] not in (0, 1):
                raise ValueError("Only binary labeled examples are supported")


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


def split_training(records: list[dict], seed: int = 1729, dev_size: int = 1000) -> tuple[list, list]:
    """Select an equal-class development set from original training records only."""
    if dev_size < 0 or dev_size % 2:
        raise ValueError("dev_size must be a nonnegative even integer")
    by_label = {label: sorted((r for r in records if r["label"] == label), key=lambda r: r["id"])
                for label in (0, 1)}
    if sum(map(len, by_label.values())) != len(records):
        raise ValueError("Training labels must be binary")
    rng = random.Random(seed)
    train, dev = [], []
    for label in (0, 1):
        pool = by_label[label]
        if len(pool) <= dev_size // 2:
            raise ValueError("Insufficient examples for disjoint development and training sets")
        rng.shuffle(pool)
        dev.extend(pool[:dev_size // 2])
        train.extend(pool[dev_size // 2:])
    return sorted(train, key=lambda r: r["id"]), sorted(dev, key=lambda r: r["id"])


def nested_anchors(records: list[dict], seed: int, max_count: int = 64) -> list[dict]:
    """Return one seeded class-interleaved ordering; every even prefix is balanced."""
    if max_count <= 0 or max_count % 2:
        raise ValueError("max_count must be a positive even integer")
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Anchor source IDs must be unique")
    if any(r["label"] not in (0, 1) for r in records):
        raise ValueError("Anchor labels must be binary")
    rng = random.Random(seed)
    pools = []
    for label in (0, 1):
        pool = sorted((r for r in records if r["label"] == label), key=lambda r: r["id"])
        if len(pool) < max_count // 2:
            raise ValueError(f"Need {max_count // 2} distinct anchors of class {label}")
        rng.shuffle(pool)
        pools.append(pool[:max_count // 2])
    return [dict(record) for pair in zip(*pools) for record in pair]


def prepare_data(dataset: str, output_dir: str | Path, seed: int = 1729,
                 dev_size: int = 1000, revision: str | None = None) -> dict[str, list[dict]]:
    """Download public data once and cache prepared records with provenance.

    IMDB HTML line break tags become spaces; other text is unchanged. No length
    filtering occurs here; token truncation belongs to the recorded model config.
    A cache created with another split seed/revision is rejected, never reused.
    """
    if dataset not in ("sst2", "imdb"):
        raise ValueError("dataset must be sst2 or imdb")
    folder = Path(output_dir) / dataset
    data_path, manifest_path = folder / "splits.json", folder / "manifest.json"
    parameters = {"schema_version": SCHEMA_VERSION, "dataset": dataset,
                  "split_seed": seed, "dev_size": dev_size, "requested_revision": revision}
    if data_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["parameters"] != parameters:
            raise ValueError(f"Data cache configuration mismatch at {folder}; use a new output directory")
        splits = json.loads(data_path.read_text())
        if _digest(splits) != manifest["splits_sha256"]:
            raise ValueError(f"Data cache checksum mismatch at {data_path}")
        assert_disjoint(splits)
        return splits

    from datasets import load_dataset
    source = "nyu-mll/glue" if dataset == "sst2" else "stanfordnlp/imdb"
    subset = "sst2" if dataset == "sst2" else None
    # Resolve the mutable Hub revision before downloading and record its commit.
    from huggingface_hub import HfApi
    resolved_revision = revision or HfApi().dataset_info(source).sha
    kwargs = {"revision": resolved_revision}
    # Request only labeled splits. A datasets builder may internally materialize
    # other splits, but no GLUE test or IMDB unsupervised records are accessed.
    source_train = load_dataset(source, subset, split="train", **kwargs)
    eval_split = "validation" if dataset == "sst2" else "test"
    source_eval = load_dataset(source, subset, split=eval_split, **kwargs)

    def convert(rows, split):
        records = []
        for index, row in enumerate(rows):
            text = row["sentence" if dataset == "sst2" else "text"]
            if dataset == "imdb":
                text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
            records.append({"id": f"{dataset}:{split}:{index}", "text": text,
                            "label": int(row["label"]), "source_split": split})
        return records

    train, dev = split_training(convert(source_train, "train"), seed, dev_size)
    raw = {"train": train, "dev": dev, "eval": convert(source_eval, eval_split)}
    splits, removed = deduplicate_splits(raw)
    manifest = {"parameters": parameters, "source": source, "subset": subset, "source_revision": resolved_revision,
                "source_fingerprints": {"train": source_train._fingerprint, "eval": source_eval._fingerprint},
                "source_dataset_version": str(source_train.info.version),
                "eval_source_split": eval_split,
                "preprocessing": "IMDB br tags to spaces; no length filtering; normalized-text dedup eval > dev > train",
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
    parser.add_argument("--dataset", choices=["sst2", "imdb"], required=True)
    parser.add_argument("--output-dir", default="artifacts/data")
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    splits = prepare_data(args.dataset, args.output_dir, args.seed)
    print(json.dumps({k: len(v) for k, v in splits.items()}))


if __name__ == "__main__":
    main()
