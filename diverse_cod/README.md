# Diverse-CoD

The multiclass decision-boundary follow-up is documented in
`BOUNDARY_STUDY_PROTOCOL.md`, `BOUNDARY_STUDY_SCREEN_DECISION.md`, and
`BOUNDARY_STUDY_RESULTS.md`. It screened AG News, Emotion, and TREC and found no
confirmed diverse-CoD advantage.

This module tests whether selecting several counterfactual explanations (CFEs)
with diverse teacher-representation directions improves few-shot knowledge
distillation beyond selecting the same number randomly. It extends the released
CoD repository while preserving its central hard-label plus soft-label loss.

## What was implemented

The pipeline prepares disjoint SST-2/IMDB train, development, and evaluation
splits; samples balanced nested anchors; generates local CFEs with 4-bit
`Qwen/Qwen2.5-3B-Instruct`; verifies every candidate against a trained teacher;
and caches logits, final-layer masked-mean representations, edit distances,
quality failures, and generation provenance. Random and diverse methods receive
the exact same eligible candidate pool. Diverse selection greedily maximizes
the minimum cosine distance between normalized vectors
`h_teacher(CFE) - h_teacher(anchor)`, with deterministic ID tie-breaking.

Distillation uses `microsoft/deberta-v3-small`, cross entropy, and
`20 * T^2 * KL(teacher || student)` with `T=2`. The fixed paper-based schedule is
10 epochs, batch 8, learning rate 5e-5, Adam betas (0.9, 0.98), epsilon 1e-6,
zero weight decay, and linear decay. All fixed-budget conditions receive 40
optimizer steps. Evaluation happens once at the final checkpoint; held-out
labels never select CFEs, hyperparameters, or student checkpoints.

## What happened on SST-2

The public `cliang1453/deberta-v3-base-sst2` teacher scored 96.44% on the 872
held-out examples. Across five anchor/training seeds, standard CoD (16 real + 16
CFEs) achieved **70.55 ± 10.12%** accuracy versus **65.67 ± 6.19%** for vanilla
KD (32 real). This is a local method reproduction with Qwen-generated CFEs, not
an exact reproduction of the paper's GPT-4o experiment.

Diversity did not improve label efficiency. With four real anchors, diverse
selection scored **58.12 ± 6.22%**, while random selection scored
**60.87 ± 7.69%**; the paired difference was -2.75 percentage points (exploratory
95% t interval [-5.13, -0.38]). With eight anchors, both methods averaged
**64.71%** over four feasible paired seeds, but one seed remained infeasible:
one anchor yielded only two valid flips after 320 attempts. No duplicate padding
or seed imputation was used. The observed standard-CoD target therefore required
16 real anchors among the tested points.

Directional selection did increase angular diversity (for example, mean selected
angle 0.389 versus 0.323 radians in the four-anchor aggregate), but that proxy did
not translate into higher accuracy. It does not prove better decision-boundary
or Hausdorff coverage. Automatic checks also cannot certify human semantic
faithfulness; the qualitative audit shows that short SST-2 phrases sometimes
produce much longer, fluent rewrites.

## Reproduce

```bash
bash scripts/setup_diverse_cod.sh
bash scripts/run_diverse_cod.sh
```

The suite is sequential on GPU 0 and resumable. To regenerate analysis without
training, run:

```bash
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/primary.json --stage analyze
```

Secondary k=16/k=64 configurations are implemented in `config/secondary.json`.
IMDB preparation and local teacher training are implemented but were not run in
this execution because the primary SST-2 hypothesis already produced a negative
result and the requested secondary benchmark was conditional on resources.
See `reports/reproducibility.md` for exact commands and `results/primary/status.json`
for every completed or infeasible run.
