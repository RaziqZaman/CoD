# Experiment guide

[Project entry point](../README.md) · [Results catalog](../results/handoff/headline_results.md)
· [Reproduction commands](../reports/reproducibility.md)

Software tests check implementation behavior; student experiments measure trained
models. Their counts and evidence are separate.

## Terms and conditions

`k` is the total student training-example budget. `seed` controls nested anchor
sampling and student training; generation has its own recorded seed. An anchor is
an original labeled training example. “Real / total” describes supervision.

At `k=32`:

| Condition | Real anchors | CFEs per anchor | Total examples |
|---|---:|---:|---:|
| `kd` | 32 | 0 | 32 |
| `cod` | 16 | 1 | 32 |
| `random_8`, `diverse_8` | 8 | 3 | 32 |
| `random_4`, `diverse_4` | 4 | 7 | 32 |
| `real_16`, `real_8`, `real_4` | 16, 8, 4 | 0 | 16, 8, 4 |

Real-only controls appear only in the initial study and have smaller budgets.
The suffix is the real-anchor count, so names change with budget: for example,
at k=64 the three-CFE arms are `random_16` and `diverse_16`. Inspect
`condition_specs()` and saved `real_count` / `total_count`.

## Initial SST-2

- **Question:** Can diverse CFEs replace independent labels?
- **Design:** Nine conditions above, seeds 0–4. Qwen2.5-3B generator; candidates
  must flip the frozen teacher. The historical sentiment prompt v1 is preserved.
- **Completed:** 43/45 cells. Seed 2 `random_8` and `diverse_8` were infeasible:
  one anchor yielded two flips after 320 attempts, below the required three.
  No duplicate padding or imputation was used.
- **Finding:** CoD 70.55 ± 10.12% versus KD 65.67 ± 6.19% (sample SD).
  CoD−KD is +4.89 points, exploratory paired 95% interval [−8.46, +18.23].
  Diverse−random is −2.75 points at four anchors. Eight-anchor means tie over
  four feasible pairs; this does not establish equivalence.
- **Evidence:** [config](../diverse_cod/config/primary.json),
  [status](../results/primary/status.json), [summary](../results/primary/analysis/summary.csv),
  [paired contrasts](../results/primary/analysis/paired_comparisons.csv),
  [figures](../results/primary/analysis/results.md).

The paired CSV stores **KD−CoD**, −4.89 points with interval [−18.23, +8.46].
Reverse both the mean and interval endpoints to present CoD−KD.

## Multiclass boundary study

- **Question:** Does diversity help with multiclass decision boundaries?
- **Screen:** AG News, Emotion, TREC; seeds 0–1; six arms; 36 completed cells.
  Advancement required at least +3 points diverse−random with both pairs feasible.
- **Confirmation:** Emotion's four-anchor allocation advanced. CoD, random-4,
  and diverse-4 ran on untouched seeds 2–4: nine more completed cells.
- **Finding:** Emotion's +10.50-point screen became −14.22 on confirmation.
  The five-seed pooled effect is −4.33 points; the success rule failed.
- **Evidence:** [protocol](../diverse_cod/BOUNDARY_STUDY_PROTOCOL.md),
  [decision](../diverse_cod/BOUNDARY_STUDY_SCREEN_DECISION.md),
  [confirmation report](../diverse_cod/BOUNDARY_STUDY_RESULTS.md),
  [per-seed CSV](../results/boundary_study/analysis/runs.csv).

Root `config.json` reflects the final Emotion invocation, not the complete screen.
Per-run `run.json` and the protocol preserve both phases. Seed coverage differs
between screen-only and confirmed arms.

## Six-dataset local reproduction

- **Question:** How does CoD behave with local Qwen2.5-3B, and with fewer labels?
- **Executed:** Amazon, CoLA, IMDB, SST-2, Yelp, Sentiment140; **budget 32**;
  seeds 0–4; six arms; 180 completed cells (60 KD/CoD, 120 extension cells).
- **Planned but unrun:** reproduction budgets 8/16/64/128/512. The separate all-budgets config
  records the plan; the main reproduction config now records executed k=32 scope. Earlier strict-filter
  attempts are provenance, not completed benchmark results.
- **Label policy:** surface-valid candidates use the requested counterfactual
  label. Teacher flips are not required; agreement is diagnostic.
- **Finding:** CoD exceeds KD on Amazon and CoLA and is lower on the other four
  datasets. This differs in protocol from primary SST-2.
- **Evidence:** [protocol](../diverse_cod/PAPER_REPRODUCTION_PROTOCOL.md),
  [executed config](../results/paper_reproduction/config.json),
  [summary](../results/paper_reproduction/analysis/summary.csv),
  [paired contrasts](../results/paper_reproduction/analysis/paired_comparisons.csv).

## Generator robustness

- **Question:** Do CoD and diversity effects persist across generator families?
- **Design:** Qwen2.5-1.5B, SmolLM2-1.7B, Qwen2.5-3B, Phi-3.5-mini; six binary
  datasets; budget 32; seeds 0–4; KD, CoD, random-8, diverse-8. Each anchor
  receives 16 initial candidates, with a targeted retry allowing up to 32.
  Paired selectors use the same final eligible pool. Requested labels supply
  supervision.
- **Completed:** 472/480 records: Qwen1.5B 118, SmolLM2 120, Qwen3B 120, Phi3.5 114.
  Eight missing records are paired random/diverse infeasibilities.
- **Finding:** mean CoD−KD across datasets is +0.20, −2.77, −9.90, +0.65 points.
  Qwen1.5B has **four positive, one tied, one negative** dataset mean.
  Diverse−random averages −4.73, +2.77, +2.85, −5.37 points.
- **Limitation:** no generator pair meets the automatic comparability band across
  all diagnostics for any individual dataset. These comparisons do not hold
  CFE quality equal. Nominal p-values across six datasets are exploratory.
- **Evidence:** [protocol](../diverse_cod/GENERATOR_ROBUSTNESS_PROTOCOL.md),
  [report](../results/generator_suite/analysis/RESULTS.md),
  [downstream CSV](../results/generator_suite/analysis/downstream.csv),
  [quality CSV](../results/generator_suite/analysis/generator_quality.csv),
  [catalog](../results/handoff/headline_results.md).

Repeated baseline settings are controls, not independent evidence of a generator
effect. Preserve per-run provenance when counting execution cost.

## Reading results responsibly

Accuracy is a percentage; differences are percentage points. `±` denotes sample
SD across seeds. Generic pages show exploratory Student-t intervals only for
at least five paired runs. Boundary confirmation uses separately defined bootstrap
intervals. Neither captures all dataset or model-family uncertainty.

Infeasible cells remain missing. A tie or an interval including zero is not an
equivalence result. Interpret majority-class collapse using macro-F1 as well as
accuracy. Automatic checks do not certify semantic faithfulness; angular spread
is a representation proxy rather than proof of boundary coverage.
