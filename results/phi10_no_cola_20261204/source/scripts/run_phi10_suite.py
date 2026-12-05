#!/usr/bin/env python3
"""Extend the frozen Phi suite to seeds 0..9, excluding CoLA.

Only seeds 5..9 are executed. Historical seeds 0..4 are referenced by the final
report. Mutable caches and all new results are isolated from historical studies.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diverse_cod.data import nested_anchors
from diverse_cod.run_experiments import load_config
from diverse_cod.run_global_study import copy_cache, now, sha256_file
from diverse_cod.utils import read_json, write_json

SUITE = Path("results/phi10_no_cola_20261204")
ARTIFACTS = Path("artifacts/phi10_no_cola_20261204")
GENERATOR = "phi35_mini"
DATASETS = ["amazon", "imdb", "sst2", "yelp", "sentiment140"]
NEW_SEEDS = list(range(5, 10))
SOURCE = Path("artifacts/generator_suite") / GENERATOR
INPUTS = ARTIFACTS / "inputs" / GENERATOR
PYTHON = ".venv-diverse-cod/bin/python"
ANALYSIS_PYTHON = ".venv-tests/bin/python"


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen extension configuration changed: {path}")
    else:
        write_json(path, value)


def configs():
    common = dict(datasets=DATASETS, seeds=NEW_SEEDS,
                  generator_configs={GENERATOR: "diverse_cod/config/generator_suite_phi35.json"},
                  source_root=str(ARTIFACTS / "inputs"))
    global_cfg = read_json("diverse_cod/config/global_selection_600.json")
    global_cfg.update(common, experiment="phi10_no_cola_global_extension_seeds5_9_v1",
                      results_dir=str(SUITE / "global"), artifacts_dir=str(ARTIFACTS / "global"))
    global_cfg["protocol"]["scope"] = "200 new conditions: Phi only, five datasets, seeds 5..9, two prompts, two policies, two selectors."
    single_cfg = read_json("diverse_cod/config/paper_single_240.json")
    single_cfg.update(common, experiment="phi10_no_cola_single_extension_seeds5_9_v1",
                      results_dir=str(SUITE / "single"), artifacts_dir=str(ARTIFACTS / "single"),
                      historical_results=str(SUITE / "kd"), historical_control_condition="kd")
    single_cfg["protocol"]["scope"] = "50 new conditions: Phi only, five datasets, seeds 5..9, unchecked and literal-flip policies."
    single_cfg["protocol"]["extension_controls"] = "Validate the shared original prefix and unchanged training settings against the new 32-original KD runs."
    kd_cfg = load_config("diverse_cod/config/generator_suite_phi35.json")
    kd_cfg.update(datasets=DATASETS, seeds=NEW_SEEDS, conditions=["kd"], budgets=[32],
                  experiment="phi10_no_cola_kd_extension_seeds5_9_v1",
                  results_dir=str(SUITE / "kd" / GENERATOR), artifacts_dir=str(INPUTS))
    # Keep the original frozen teacher paths. The CLI's artifacts override would
    # rewrite those paths and must not be used for this extension.
    return {"kd": kd_cfg, "single": single_cfg, "global": global_cfg}


def prepare():
    plan = dict(experiment="phi10_no_cola_550_v1", generator=GENERATOR,
                datasets=DATASETS, seeds=list(range(10)), new_seeds=NEW_SEEDS,
                planned=550, historical_reused=275, new_planned=275,
                methods=["kd", "single", "single_flip", "paper_global_diverse",
                         "strategy_global_diverse", "paper_global_boundary", "strategy_global_boundary",
                         "paper_strict_global_diverse", "strategy_strict_global_diverse",
                         "paper_strict_global_boundary", "strategy_strict_global_boundary"],
                historical_roots={"kd": "results/generator_suite/phi35_mini",
                                  "single": "results/paper_single_20261204",
                                  "global": "results/global_selection_20261204"},
                reporting="Combine historical seeds 0..4 with new seeds 5..9; preserve infeasible outcomes and matched-seed KD deltas.")
    freeze(SUITE / "suite_config.json", plan)
    for name, config in configs().items():
        freeze(SUITE / "configs" / f"{name}.json", config)
    source_files = [Path(__file__).relative_to(ROOT), Path("scripts/run_phi10_kd.py"),
                    Path("diverse_cod/run_single_study.py")]
    source_record = {str(p): sha256_file(p) for p in source_files}
    freeze(SUITE / "runner_source_hashes.json", source_record)
    for path in source_files:
        target = SUITE / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(path, target)
    record = {}
    for dataset in DATASETS:
        print(json.dumps(dict(stage="prepare_inputs", dataset=dataset, at=now())), flush=True)
        copy_cache(SOURCE / "data" / dataset, INPUTS / "data" / dataset)
        copy_cache(SOURCE / "scored" / dataset, INPUTS / "scored" / dataset)
        copy_cache(Path("artifacts/global_selection_20261204") / GENERATOR / "teacher_cache" / dataset,
                   INPUTS / "teacher_cache" / dataset)
        # Include prior custom generations, including cached attempts beyond 16.
        copy_cache(Path("artifacts/global_selection_20261204") / GENERATOR / "strategy/generation" / dataset,
                   INPUTS / "generation" / dataset)
        copy_cache(Path("artifacts/global_selection_20261204") / GENERATOR / "paper/generation" / dataset,
                   ARTIFACTS / "global" / GENERATOR / "paper/generation" / dataset)
        # Reuse one-output generations for any original shared between seeds.
        for kind in ("generation", "teacher_cache"):
            copy_cache(Path("artifacts/paper_single_20261204") / GENERATOR / kind / dataset,
                       ARTIFACTS / "single" / GENERATOR / kind / dataset)
        split_path = INPUTS / "data" / dataset / "splits.json"
        splits = read_json(split_path)
        for seed in range(5):
            expected = nested_anchors(splits["train"], seed, 32)
            historical = read_json(SOURCE / "scored" / dataset / f"seed{seed}.json")
            assert [(r["id"], r["text"], r["label"]) for r in expected] == [
                (r["id"], r["text"], r["label"]) for r in historical], (dataset, seed)
        record[dataset] = {
            "source_splits_sha256": sha256_file(SOURCE / "data" / dataset / "splits.json"),
            "copied_splits_sha256": sha256_file(split_path),
            "source_evaluation_sha256": sha256_file(SOURCE / "scored" / dataset / "evaluation.json"),
            "historical_sampler_reproduced_seeds": list(range(5)),
            "new_original_ids": {str(seed): [r["id"] for r in nested_anchors(splits["train"], seed, 32)]
                                 for seed in NEW_SEEDS},
        }
        assert record[dataset]["source_splits_sha256"] == record[dataset]["copied_splits_sha256"]
    freeze(SUITE / "input_preflight.json", record)
    return plan


def verify_new_inputs():
    for dataset in DATASETS:
        expected = read_json(SOURCE / "scored" / dataset / "evaluation.json")
        actual = read_json(INPUTS / "scored" / dataset / "evaluation.json")
        if actual != expected:
            raise ValueError(f"Extension evaluation differs from frozen evaluation: {dataset}")
        ids = read_json(SUITE / "input_preflight.json")[dataset]["new_original_ids"]
        for seed in NEW_SEEDS:
            anchors = read_json(INPUTS / "scored" / dataset / f"seed{seed}.json")
            if [r["id"] for r in anchors] != ids[str(seed)]:
                raise ValueError(f"Extension sampling changed: {dataset}/{seed}")
    write_json(SUITE / "input_postflight.json", dict(ok=True, at=now(), datasets=DATASETS,
               seeds=NEW_SEEDS, frozen_evaluation_identical=True))


def execute(name, command, state):
    state.update(stage=name, stage_started_at=now(), command=command)
    write_json(SUITE / "execution.json", state)
    print(json.dumps(dict(stage="command_start", name=name, command=command, at=now())), flush=True)
    timer = time.perf_counter()
    child = subprocess.Popen(command, cwd=ROOT)
    state["child_pid"] = child.pid
    write_json(SUITE / "execution.json", state)
    code = child.wait()
    outcome = dict(stage=name, exit_code=code, seconds=time.perf_counter()-timer, finished_at=now())
    state["stages"].append(outcome)
    write_json(SUITE / "execution.json", state)
    print(json.dumps(outcome), flush=True)
    if code:
        raise RuntimeError(f"Stage {name} exited with {code}")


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
        state = dict(status="running", started_at=now(), pid=os.getpid(), stages=[], planned=550)
        timer = time.perf_counter()
        try:
            execute("kd", [PYTHON, "-u", "scripts/run_phi10_kd.py", "--config",
                            str(SUITE / "configs/kd.json")], state)
            verify_new_inputs()
            execute("single", [PYTHON, "-u", "-m", "diverse_cod.run_single_study", "--config",
                                str(SUITE / "configs/single.json")], state)
            execute("global", [PYTHON, "-u", "-m", "diverse_cod.run_global_study", "--config",
                                str(SUITE / "configs/global.json")], state)
            execute("global_analysis", [ANALYSIS_PYTHON, "-m", "diverse_cod.analyze_global_study",
                     "--root", str(SUITE / "global")], state)
            execute("global_audit", [ANALYSIS_PYTHON, "scripts/verify_global_study.py", "--root",
                     str(SUITE / "global"), "--output", str(SUITE / "global/analysis/final_audit.json")], state)
            execute("combined_report", [ANALYSIS_PYTHON, "scripts/report_phi10_suite.py",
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
