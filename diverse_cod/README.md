# Diverse-CoD pipeline

Start with the [project README](../README.md), [experiment guide](../docs/EXPERIMENTS.md),
and [reproduction guide](../reports/reproducibility.md).

| Study | Protocol / definition | Results |
|---|---|---|
| Initial SST-2 | [Experiment guide](../docs/EXPERIMENTS.md#initial-sst-2) | [Tables and figures](../results/primary/analysis/results.md) |
| Multiclass | [Protocol](BOUNDARY_STUDY_PROTOCOL.md), [screening decision](BOUNDARY_STUDY_SCREEN_DECISION.md) | [Confirmation report](BOUNDARY_STUDY_RESULTS.md) |
| Six-dataset reproduction | [Protocol and executed scope](PAPER_REPRODUCTION_PROTOCOL.md) | [Tables and figures](../results/paper_reproduction/analysis/results.md) |
| Generator robustness | [Protocol](GENERATOR_ROBUSTNESS_PROTOCOL.md) | [Findings](../results/generator_suite/analysis/RESULTS.md) |

Saved student experiments use total budget 32, except initial real-only controls
with 4, 8, or 16 examples. Wider reproduction budgets were planned but are not
completed results. IMDB **was** run later, with the implemented short-review
filter of at most 300 characters.

The student is `microsoft/deberta-v3-small`. The objective is hard-label cross
entropy plus `20 * T^2 * KL(teacher || student)`, with `T=2`. Training uses
10 epochs, batch 8, learning rate 5e-5, Adam betas (0.9, 0.98), epsilon 1e-6,
zero weight decay, and linear decay. A 32-example condition receives 40 optimizer
steps; real-only controls receive fewer.

Random and diverse selection share eligible candidates. Diverse selection
greedily maximizes minimum cosine distance among normalized vectors
`h_teacher(CFE) - h_teacher(anchor)`, using final-layer masked-mean teacher
representations and deterministic ID tie-breaking.

Initial SST-2 and boundary studies require teacher flips; later nominal-label
studies do not. Inspect each saved `run.json`, especially `require_teacher_flip`.
Student evaluation is at the final checkpoint. Teacher selection uses development
data, with limited inherited provenance for the external SST-2 checkpoint.

```bash
# CPU analysis from saved metrics.
.venv-analysis/bin/python -m diverse_cod.analyze \
  --root results/primary --output /tmp/cod-primary-analysis

# New GPU run, with separate output directories.
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/primary.json --stage all \
  --results-dir runs/primary --artifacts-dir artifacts/reruns/primary
```

The [reproduction guide](../reports/reproducibility.md) covers every study and
saved-data replay. The [extension guide](../docs/EXTENDING.md) maps modules to
changes and provides a worked configuration.
