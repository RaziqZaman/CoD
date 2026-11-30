# Decision-boundary study protocol (fixed before outcome inspection)

The study screens three public multiclass text datasets chosen for distinct class
geometry: AG News (topic), `dair-ai/emotion` (affect), and TREC coarse (question
type). All attempted datasets and runs are retained and reported.

## Fixed screening design

- Budget: 32 teacher-scored training examples per student condition.
- Screen seeds: 0 and 1.
- Comparisons: standard CoD (`16 original + 16 CFE`), random versus diverse
  selection with four anchors/seven CFEs and eight anchors/three CFEs, plus KD.
- Random and diverse selectors receive the identical eligible candidate pool.
- Primary metric: held-out accuracy; macro-F1 and teacher agreement are secondary.
- A screening signal requires a mean diverse-minus-random accuracy improvement of
  at least 3 percentage points at either allocation, with both seed pairs feasible.
- No dataset, allocation, seed, retry, or metric is removed based on its outcome.

## Confirmation rule

Only datasets meeting the screening signal advance. The selected allocation is
frozen, and seeds 2, 3, and 4 are generated and trained without inspecting
intermediate student outcomes. A claimed success requires (1) positive mean
diverse-minus-random accuracy on confirmation seeds, (2) a positive pooled paired
bootstrap 95% confidence interval, and (3) diverse CoD at least matching standard
CoD while random selection falls below standard CoD on the pooled runs. Otherwise
the result is reported as exploratory or negative, not a success.

Teacher checkpoints are trained locally from DeBERTa-v3-base using only each
prepared training split; epoch selection uses development data. Official test (or
the SST-style official validation split) is never used for generation, selection,
training, retries, or checkpoint choice.

For datasets without an official development split, the development set is a
fixed proportionally stratified sample of the original training split (2,000 AG
News examples and 600 TREC examples). Emotion uses its official development split.

## Handoff and reproduction

This protocol records the original screening/confirmation rule. The completed
scope is 36 screen cells plus nine Emotion confirmation cells.
[Screen config](config/boundary_study.json),
[confirmation config](config/boundary_confirmation.json),
[screening decision](BOUNDARY_STUDY_SCREEN_DECISION.md), and
[results](BOUNDARY_STUDY_RESULTS.md) retain both phases.
Use the [reproduction guide](../reports/reproducibility.md) to run them in order.
