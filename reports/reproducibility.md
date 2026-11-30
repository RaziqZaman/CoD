# Reproduction and validation guide

[Start here](../README.md) · [Study definitions](../docs/EXPERIMENTS.md) ·
[Data and artifacts](../docs/DATA_AND_ARTIFACTS.md) ·
[Validation record](validation.md)

Run commands from the repository root. Choose a tier: inspecting saved results
needs no GPU; replaying a student needs the GPU environment and public student
weights; full regeneration additionally downloads datasets/generators and trains
teachers. Use new output directories to keep the committed record intact.

## 1. Read or recompute saved results on CPU

No installation is needed to read the [catalog](../results/handoff/headline_results.md),
[research report](research_report.md), CSVs, or PNG/PDF figures on GitHub.

For computation, use Python 3.12 and the small pinned analysis environment:

```bash
bash scripts/setup_diverse_cod.sh --analysis
.venv-analysis/bin/python -m pip check
.venv-analysis/bin/python -m diverse_cod.analyze \
  --root results/primary --output /tmp/cod-analysis/primary
.venv-analysis/bin/python -m diverse_cod.analyze \
  --root results/boundary_study --output /tmp/cod-analysis/boundary_study
.venv-analysis/bin/python -m diverse_cod.analyze \
  --root results/paper_reproduction --output /tmp/cod-analysis/paper_reproduction
```

Per-generator analysis and the combined report:

```bash
for model in qwen25_15b smollm2_17b qwen25_3b phi35_mini; do
  .venv-analysis/bin/python -m diverse_cod.analyze \
    --root "results/generator_suite/${model}" \
    --output "/tmp/cod-analysis/${model}"
done
.venv-analysis/bin/python -m diverse_cod.analyze_generator_suite \
  --root . --output /tmp/cod-analysis/generator_suite --section all
.venv-analysis/bin/python -m diverse_cod.summarize_studies \
  --root . --output /tmp/cod-analysis/handoff
```

These commands use committed metrics and compact candidate diagnostics, not
ignored working caches. `--section downstream` or `--section quality` can run
either generator summary independently. Generated outputs in `/tmp` are safe to
compare with the committed outputs; PDF metadata may vary even when numbers match.

## 2. Validate the handoff and software

```bash
# File hashes, references, and upload checks; no model training.
python3 scripts/verify_handoff.py

# Also recompute metrics from saved predictions; NumPy is required.
.venv-analysis/bin/python scripts/verify_handoff.py --metrics

# Lightweight tests available in the analysis environment.
.venv-analysis/bin/python -m pytest -q \
  diverse_cod/tests/test_analysis.py diverse_cod/tests/test_runner.py

# Full integrity suite in a separate CPU environment.
bash scripts/setup_diverse_cod.sh --cpu-tests
.venv-tests/bin/python -m pytest -q diverse_cod/tests
```

The suite tests data separation/sampling, generation and retry bookkeeping,
selection eligibility and budgets, distillation integrity, paired analysis,
config inheritance, and output isolation. See [validation.md](validation.md) for
the actual checked revision, environment, commands, and outcomes. Unit tests,
recomputed historical metrics, and newly trained student runs are separate checks.

## 3. Replay a saved student experiment on GPU

The original machine used Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8, an NVIDIA
RTX 5080 (`sm_120`), and driver 580.178.04. The GPU installer consumes the
committed lockfile and runs a real CUDA forward/backward smoke test:

```bash
bash scripts/setup_diverse_cod.sh
.venv-diverse-cod/bin/python -m diverse_cod.replay \
  --run results/primary/sst2/k32/seed0/kd \
  --output runs/replay-primary-kd
```

The replay uses the saved training rows, hard labels, teacher logits, evaluation
rows, and original student settings. Only the pinned public student model must
be available or downloaded; no teacher or generator regeneration is required.
Replay inputs are packaged for all **740** completed metric records. Change
`--run` to another completed run and use a distinct output path.

The primary KD seed-0 replay was executed during handoff validation: 32 training
examples, 40 optimizer steps, 872 evaluation examples, accuracy
`0.5791284403669725`, matching the saved result. IDs, labels, predictions, and
probability arrays also matched the original. This one check does not claim
every run was retrained or bitwise equality across different GPU/software stacks.

## 4. Regenerate experiments from source data and models

The following are full GPU experiments, not quick validation commands. They
download public models/data and regenerate teacher/generator caches. Model
weights, full source splits, and representation caches are intentionally not in
Git. Exact historical teachers are not guaranteed when retrained: their original
training manifests did not record a base-model revision. The current pinned base
revision improves future reproducibility but does not prove historical identity.

Initial SST-2:

```bash
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/primary.json --stage all \
  --results-dir runs/primary --artifacts-dir artifacts/reruns/primary
```

Six-dataset executed scope, budget 32:

```bash
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/paper_reproduction.json --stage all --budgets 32 \
  --results-dir runs/paper_reproduction \
  --artifacts-dir artifacts/reruns/paper_reproduction
```

Boundary study: reproduce both declared phases using the same fresh study folders:

```bash
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/boundary_study.json --stage all \
  --results-dir runs/boundary_study --artifacts-dir artifacts/reruns/boundary_study
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/boundary_confirmation.json --stage all \
  --results-dir runs/boundary_study --artifacts-dir artifacts/reruns/boundary_study
```

Generator studies:

```bash
for model in qwen15 smollm qwen3 phi35; do
  .venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
    --config "diverse_cod/config/generator_suite_${model}.json" --stage all \
    --results-dir "runs/generator_suite/${model}" \
    --artifacts-dir "artifacts/reruns/generator_suite/${model}"
done
```

These fresh generator directories retrain their local teachers separately.
For a resource-efficient new comparative study, explicitly configure shared,
frozen teacher paths and preserve their provenance across generators.

Restrict a new run with `--datasets sst2 --seeds 0 --conditions kd cod`.
Stages are `prepare`, `teacher`, `kd`, `generate`, `select`, `train`,
and `analyze`; `all` runs the pipeline. Resume with the identical config and
output paths. Current data-cache schema 2 records the development sampler;
ambiguous legacy caches are rejected, so use fresh artifact directories instead
of copying old working caches into a new run. A condition lacking enough CFEs is recorded as
infeasible, not silently filled.

The original output paths already contain metrics, so an unmodified command may
resume/skip completed training. `--results-dir` and `--artifacts-dir` distinguish
a fresh run; the latter also remaps local teacher paths. Do not call an analysis
rerun a new training run.

## Environment and expected resources

Analysis needs CPU, NumPy, SciPy, and matplotlib; no CUDA or API credentials.
CPU integrity tests also install CPU PyTorch/Transformers. GPU execution uses the
locked Linux CUDA 12.8 stack, including bitsandbytes for NF4 generators. The
upstream `requirements.txt` is not the environment for this branch.

Recorded runtimes/VRAM are in each run's metrics and summary CSVs. They are
measurements on the original hardware, not fresh-machine wall-clock estimates:
downloads, teacher fitting, generation, and cache warm-up add time. The initial
study alone recorded about 515.5 generation GPU-seconds and 141.0 student-training
seconds; these do not estimate the cost of all later studies. Plan disk space for
multiple model weights and caches beyond the repository package.

Original teacher training time also varied substantially: the AG News boundary
teacher took about 52.5 minutes, Emotion about 6 minutes, and TREC about 1.7
minutes on the RTX 5080. These measurements exclude downloads and other stages.

Development sampling is also versioned in configs: primary SST-2 uses the
historical balanced 500/500 development set; later studies use proportional
sampling (442/558 for later SST-2). Preserve this setting when rerunning a study.

Dataset revisions and preprocessing are recorded in
[evidence/provenance](../evidence/provenance/). The external SST-2 teacher, student,
and local generators have saved revision pins. Initial SST-2 uses the historical
sentiment-specific prompt version v1; later paper/boundary/generator studies use
v2. Current configs preserve these versions, and tests compare v1 with the
archived prompt wording. GPU numerical differences can
change a new optimization trajectory even when data and seeds match.

## Share this branch

After reviewing the local changes and passing validation:

```bash
git status --short
git add -A
git commit -m "Make experiment branch reproducible and ready for project handoff"
git push origin diverse-cod
```

Send the [branch link](https://github.com/RaziqZaman/CoD/tree/diverse-cod).
The local package under `dist/`, when generated, is a source snapshot without
Git history; normal `git push` is the direct way to publish this branch.
