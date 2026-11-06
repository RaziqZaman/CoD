# Reproducibility and execution guide

## Environment and provenance

- Source revision before changes: `355b1f0167919d6fc2f31335196726557601c78b`
- Feature branch: `diverse-cod`
- Python 3.12.3; PyTorch 2.8.0+cu128; CUDA runtime 12.8
- GPU: NVIDIA GeForce RTX 5080, compute capability 12.0, native `sm_120`
- Driver: 580.178.04
- Teacher: `cliang1453/deberta-v3-base-sst2` at revision
  `a579fa751a590468d91d02ce4a6bc4618f17681e`
- Student: `microsoft/deberta-v3-small` at revision
  `a36c739020e01763fe789b4b85e2df55d6180012`
- Generator: `Qwen/Qwen2.5-3B-Instruct` at revision
  `aa8e72537993ba99e69dfaafa59ed015b17504d1`, 4-bit NF4

`requirements-diverse-cod.lock.txt` records the full installed environment. The
original repository requirements were not installed because they contain
machine-specific conda paths and PyTorch 2.6/CUDA 12.4, which lacks native
Blackwell support. The real mixed-precision forward/backward smoke result is in
`results/environment/cuda_smoke.json`.

## Data

SST-2 uses GLUE train for training/development and the public validation split
as untouched evaluation. A balanced 1,000-example development set is drawn from
train with seed 1729. Normalized exact duplicates are removed with priority
evaluation > development > train. Final counts are 65,978/1,000/872. GLUE's
hidden-label test split is never used. The exact source revision, fingerprints,
split hashes, removals, and label counts are in `artifacts/data/sst2/manifest.json`.

IMDB uses official train split into train/development and official labeled test
for evaluation. Unlike the legacy code, it does not filter reviews to 300
characters. Model inputs are explicitly truncated to 256 tokens.

## Commands

One command after setup reruns the primary suite:

```bash
bash scripts/run_diverse_cod.sh
```

Stages can be resumed independently:

```bash
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments --stage prepare
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments --stage teacher
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments --stage kd --seeds 0
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments --stage generate --seeds 0
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments --stage train --seeds 0
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments --stage analyze
```

Secondary budgets:

```bash
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/secondary.json --stage all
```

IMDB (prepares full reviews, trains its teacher once, then runs the suite):

```bash
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/primary.json --stage all --datasets imdb
```

## Departures and limits

The paper used GPT-4o; this project uses local Qwen. It described paired
input/CFE minibatches, while this implementation follows the released code's
flattened examples. The paper searched learning rate; this project fixes 5e-5
without consulting evaluation labels. The external SST-2 teacher's original
training/checkpoint-selection details are incomplete. Seed-level intervals are
conditional on one fixed evaluation set and do not capture dataset/model-family
uncertainty. Surface checks and teacher flips are not human semantic validation.
