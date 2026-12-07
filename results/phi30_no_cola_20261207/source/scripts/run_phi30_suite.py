#!/usr/bin/env python3
"""Extend the frozen Phi-only, no-CoLA suite with seeds 10--29.

Seeds 0--9 are read from their historical locations by the final reporter.
All mutable caches, fits, status files, and reports for this extension are isolated.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_phi10_suite as previous
from diverse_cod.data import nested_anchors
from diverse_cod.run_global_study import copy_cache, now, sha256_file
from diverse_cod.utils import read_json, write_json

SUITE = Path("results/phi30_no_cola_20261207")
ARTIFACTS = Path("artifacts/phi30_no_cola_20261207")
PRIOR_SUITE = Path("results/phi10_no_cola_20261204")
PRIOR_ARTIFACTS = Path("artifacts/phi10_no_cola_20261204")
GENERATOR = previous.GENERATOR
DATASETS = previous.DATASETS
NEW_SEEDS = list(range(10, 30))
INPUTS = ARTIFACTS / "inputs" / GENERATOR
PRIOR_INPUTS = PRIOR_ARTIFACTS / "inputs" / GENERATOR
PYTHON = previous.PYTHON
ANALYSIS_PYTHON = previous.ANALYSIS_PYTHON

# Reuse the tested status, subprocess, input verification, and freeze helpers.
previous.SUITE = SUITE
previous.ARTIFACTS = ARTIFACTS
previous.INPUTS = INPUTS
previous.NEW_SEEDS = NEW_SEEDS
freeze = previous.freeze
execute = previous.execute


def configs():
    configs = {name: read_json(PRIOR_SUITE / "configs" / f"{name}.json")
               for name in ("kd", "single", "global")}
    for name, config in configs.items():
        config.update(seeds=NEW_SEEDS,
                      experiment=f"phi30_no_cola_{name}_extension_seeds10_29_v1")
        assert config["datasets"] == DATASETS
        if name == "kd":
            config.update(results_dir=str(SUITE / "kd" / GENERATOR),
                          artifacts_dir=str(INPUTS))
        else:
            config.update(results_dir=str(SUITE / name),
                          artifacts_dir=str(ARTIFACTS / name),
                          source_root=str(ARTIFACTS / "inputs"))
    configs["single"]["historical_results"] = str(SUITE / "kd")
    configs["single"]["protocol"]["scope"] = (
        "200 new conditions: Phi only, five datasets, seeds 10..29, "
        "unchecked and literal-flip policies.")
    configs["global"]["protocol"]["scope"] = (
        "800 new conditions: Phi only, five datasets, seeds 10..29, "
        "two prompts, two policies, two selectors.")
    return configs


def prepare():
    prior_plan = read_json(PRIOR_SUITE / "suite_config.json")
    plan = dict(experiment="phi30_no_cola_1650_v1", generator=GENERATOR,
                datasets=DATASETS, seeds=list(range(30)), new_seeds=NEW_SEEDS,
                planned=1650, historical_reused=550, new_planned=1100,
                methods=prior_plan["methods"], historical_roots={
                    **prior_plan["historical_roots"], "seeds5_9": str(PRIOR_SUITE)},
                reporting="Combine historical seeds 0..9 with new seeds 10..29; "
                          "preserve infeasible outcomes and matched-seed comparisons.")
    assert len(plan["methods"]) * len(DATASETS) * len(NEW_SEEDS) == 1100
    freeze(SUITE / "suite_config.json", plan)
    for name, config in configs().items():
        freeze(SUITE / "configs" / f"{name}.json", config)
    source_files = [Path(__file__).relative_to(ROOT), Path("scripts/run_phi10_suite.py"),
                    Path("scripts/run_phi10_kd.py"), Path("scripts/report_phi30_suite.py"),
                    Path("scripts/report_phi10_suite.py"),
                    Path("diverse_cod/run_single_study.py")]
    freeze(SUITE / "runner_source_hashes.json",
           {str(p): sha256_file(p) for p in source_files})
    for path in source_files:
        target = SUITE / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(path, target)
    record = {}
    for dataset in DATASETS:
        print(json.dumps(dict(stage="prepare_inputs", dataset=dataset, at=now())), flush=True)
        for kind in ("data", "scored"):
            copy_cache(PRIOR_INPUTS / kind / dataset, INPUTS / kind / dataset)
        prior_global = PRIOR_ARTIFACTS / "global" / GENERATOR
        copy_cache(prior_global / "teacher_cache" / dataset,
                   INPUTS / "teacher_cache" / dataset)
        copy_cache(prior_global / "strategy" / "generation" / dataset,
                   INPUTS / "generation" / dataset)
        copy_cache(prior_global / "paper" / "generation" / dataset,
                   ARTIFACTS / "global" / GENERATOR / "paper" / "generation" / dataset)
        for kind in ("generation", "teacher_cache"):
            copy_cache(PRIOR_ARTIFACTS / "single" / GENERATOR / kind / dataset,
                       ARTIFACTS / "single" / GENERATOR / kind / dataset)
        splits = read_json(INPUTS / "data" / dataset / "splits.json")
        for seed in range(10):
            expected = nested_anchors(splits["train"], seed, 32)
            historical = read_json(PRIOR_INPUTS / "scored" / dataset / f"seed{seed}.json")
            if [(r["id"], r["text"], r["label"]) for r in expected] != [
                    (r["id"], r["text"], r["label"]) for r in historical]:
                raise ValueError(f"Historical original sampling changed: {dataset}/{seed}")
        record[dataset] = {
            "source_splits_sha256": sha256_file(PRIOR_INPUTS / "data" / dataset / "splits.json"),
            "copied_splits_sha256": sha256_file(INPUTS / "data" / dataset / "splits.json"),
            "source_evaluation_sha256": sha256_file(PRIOR_INPUTS / "scored" / dataset / "evaluation.json"),
            "historical_sampler_reproduced_seeds": list(range(10)),
            "new_original_ids": {str(seed): [r["id"] for r in nested_anchors(splits["train"], seed, 32)]
                                 for seed in NEW_SEEDS},
        }
        if record[dataset]["source_splits_sha256"] != record[dataset]["copied_splits_sha256"]:
            raise ValueError(f"Frozen splits differ: {dataset}")
    freeze(SUITE / "input_preflight.json", record)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    SUITE.mkdir(parents=True, exist_ok=True)
    with (SUITE / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare()
        if args.prepare_only:
            print(json.dumps(plan, indent=2))
            return
        state = dict(status="running", started_at=now(), pid=os.getpid(), stages=[],
                     planned=1650, new_planned=1100, historical_reused=550)
        timer = time.perf_counter()
        try:
            execute("kd", [PYTHON, "-u", "scripts/run_phi10_kd.py", "--config",
                            str(SUITE / "configs/kd.json")], state)
            previous.verify_new_inputs()
            execute("single", [PYTHON, "-u", "-m", "diverse_cod.run_single_study", "--config",
                                str(SUITE / "configs/single.json")], state)
            execute("global", [PYTHON, "-u", "-m", "diverse_cod.run_global_study", "--config",
                                str(SUITE / "configs/global.json")], state)
            execute("global_analysis", [ANALYSIS_PYTHON, "-m", "diverse_cod.analyze_global_study",
                     "--root", str(SUITE / "global")], state)
            execute("global_audit", [ANALYSIS_PYTHON, "scripts/verify_global_study.py", "--root",
                     str(SUITE / "global"), "--output", str(SUITE / "global/analysis/final_audit.json")], state)
            execute("combined_report", [ANALYSIS_PYTHON, "scripts/report_phi30_suite.py",
                                        "--root", str(SUITE)], state)
            state.update(status="completed", finished_at=now(), seconds=time.perf_counter()-timer)
        except Exception as exc:
            state.update(status="failed", finished_at=now(), seconds=time.perf_counter()-timer,
                         error=str(exc), traceback=traceback.format_exc())
            raise
        finally:
            write_json(SUITE / "execution.json", state)


if __name__ == "__main__":
    main()
