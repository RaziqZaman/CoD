#!/usr/bin/env python3
"""Train added KD seeds on verified, frozen historical splits without re-splitting."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diverse_cod.data import _digest, assert_disjoint, condition_specs
from diverse_cod.run_experiments import _train_one, load_config, score_data
from diverse_cod.utils import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if config["conditions"] != ["kd"] or config["budgets"] != [32]:
        raise ValueError("This frozen-input runner only supports the 32-original KD control")
    root = Path(config["results_dir"])
    old = read_json(root / "status.json")["runs"] if (root / "status.json").exists() else []
    by_key = {(r["dataset"], r["budget"], r["seed"], r["condition"]): r for r in old}
    for dataset in config["datasets"]:
        for seed in config["seeds"]:
            key = (dataset, 32, seed, "kd")
            by_key.setdefault(key, dict(dataset=dataset, budget=32, seed=seed, condition="kd", status="pending"))

    def save_status():
        write_json(root / "status.json", dict(runs=list(by_key.values()), config=config, requested_conditions=["kd"]))

    write_json(root / "config.json", config)
    save_status()
    for dataset in config["datasets"]:
        folder = Path(config["artifacts_dir"]) / "data" / dataset
        manifest, splits = read_json(folder / "manifest.json"), read_json(folder / "splits.json")
        if _digest(splits) != manifest["splits_sha256"]:
            raise ValueError(f"Frozen split checksum changed: {dataset}")
        if manifest["source_revision"] != config["dataset_revisions"][dataset]:
            raise ValueError(f"Frozen dataset revision changed: {dataset}")
        if manifest["parameters"]["split_seed"] != config["split_seed"]:
            raise ValueError(f"Frozen split seed changed: {dataset}")
        assert_disjoint(splits)
        print(json.dumps(dict(stage="frozen_kd_dataset", dataset=dataset)), flush=True)
        anchors_by_seed, evaluation = score_data(dataset, splits, config)
        for seed in config["seeds"]:
            _train_one(dataset, 32, seed, anchors_by_seed[seed], {}, evaluation,
                       condition_specs(32)[0], config, by_key, save_status)
            print(json.dumps(dict(stage="kd_result", **by_key[(dataset, 32, seed, "kd")])), flush=True)


if __name__ == "__main__":
    main()
