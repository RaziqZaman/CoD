# Diverse-CoD research report

[Project entry point](../README.md) · [Experiment definitions](../docs/EXPERIMENTS.md)
· [Generated statistics](../results/handoff/headline_results.md)

## Question and method

Can several directionally different counterfactual explanations (CFEs) compensate
for fewer real labels in few-shot knowledge distillation? We compare random and
diverse selections from identical candidate pools, holding the total student
training budget at 32 examples. KD uses 32 originals; CoD uses 16 originals and
one CFE each; the extension uses 8 originals plus three CFEs each or 4 originals
plus seven CFEs each. Initial real-only 16/8/4 controls have smaller total budgets.

The diversity vector is the normalized difference between a candidate and anchor
in the teacher's final hidden layer, pooled by masked mean. A deterministic greedy
max-min selector spreads these directions. This is a representation proxy, not a
measurement or proof of complete decision-boundary coverage.

The student is DeBERTa-v3-small. The shared fixed objective is cross entropy plus
`20 × T² × KL(teacher || student)`, with `T=2`; training uses 10 epochs and
learning rate 5e-5. Student evaluation occurs once at the final checkpoint.

## Study 1: initial SST-2, teacher-verified CFEs

| Condition | Real / total | Seeds | Accuracy mean ± sample SD |
|---|---:|---:|---:|
| CoD | 16 / 32 | 5 | 70.55 ± 10.12% |
| KD | 32 / 32 | 5 | 65.67 ± 6.19% |
| Random-8 | 8 / 32 | 4 | 64.71 ± 11.31% |
| Diverse-8 | 8 / 32 | 4 | 64.71 ± 11.90% |
| Random-4 | 4 / 32 | 5 | 60.87 ± 7.69% |
| Diverse-4 | 4 / 32 | 5 | 58.12 ± 6.22% |
| Real-only 16 | 16 / 16 | 5 | 62.82 ± 7.70% |
| Real-only 8 | 8 / 8 | 5 | 59.29 ± 3.57% |
| Real-only 4 | 4 / 4 | 5 | 56.58 ± 3.89% |

CoD−KD was +4.89 percentage points, with exploratory paired 95% t interval
[−8.46, +18.23]. This is an uncertain positive point estimate, not conclusive
replication. The [paired CSV](../results/primary/analysis/paired_comparisons.csv)
stores the reverse contrast, KD−CoD, so its interval has the opposite sign.

At four anchors, diverse−random was −2.75 points, interval [−5.13, −0.38].
At eight anchors, the four feasible pairs tied on average; no five-pair interval
was reported. Seed 2 failed for both arms because an anchor produced only two
teacher flips after 320 attempts. It was not padded or imputed.

Directional diversity increased but accuracy did not. Short phrase anchors could
yield long rewrites despite passing automatic checks. See
[full results](../results/primary/analysis/results.md) and
[qualitative evidence](../evidence/audits/).

## Study 2: multiclass screen and fresh-seed confirmation

Three multiclass datasets—AG News, Emotion, TREC—were screened with seeds 0–1.
Emotion's four-anchor allocation passed the declared threshold at +10.50 points
diverse−random. The gain came entirely from seed 0; seed 1 tied.

On untouched confirmation seeds 2–4, effects were −17.35, −0.15, and −25.15
points: mean **−14.22**. The confirmation bootstrap interval was [−25.15, −0.15];
the pooled five-seed effect was −4.33, interval [−18.56, +9.13].
The study's success rule failed. The screen cannot be presented as a positive
final result. See the [protocol](../diverse_cod/BOUNDARY_STUDY_PROTOCOL.md),
[decision](../diverse_cod/BOUNDARY_STUDY_SCREEN_DECISION.md), and
[confirmation report](../diverse_cod/BOUNDARY_STUDY_RESULTS.md).

## Study 3: six-dataset local reproduction

This study changed the CFE policy: requested counterfactual labels supervise
surface-valid examples, without requiring teacher agreement. Its 180 completed
records cover six datasets, five seeds, **budget 32**, and six arms. Of these,
60 are KD/CoD reproduction cells and 120 are random/diverse extension cells.
The broader six-budget KD/CoD plan was not completed.

Regular CoD exceeded KD on Amazon and CoLA and fell below it on IMDB, SST-2, Yelp,
and Sentiment140. Results include severe majority-class collapse in some arms.
The primary SST-2 CoD result and this study's SST-2 result have different
prompts (v1 versus v2), generation settings, and eligibility protocols and must
not be combined as repetitions.

This is a documented local-generator substitution for the paper's GPT-4o setup,
not exact regeneration of the paper. See the
[protocol](../diverse_cod/PAPER_REPRODUCTION_PROTOCOL.md) and
[all tables](../results/paper_reproduction/analysis/results.md).

## Study 4: generator robustness

Four open generators were evaluated with matched downstream settings, the same
six datasets, five seeds, and KD/CoD/random-8/diverse-8. Surface-valid pools used
16 initial candidates per anchor, with targeted retries up to 32, and nominal
requested labels. Paired selectors use the same final eligible pool. There are
472/480 metric
records; eight paired random/diverse cells were infeasible.

| Generator | Mean CoD−KD (pp) | Positive / tied / negative dataset means | Mean diverse−random (pp) |
|---|---:|---|---:|
| Qwen2.5-1.5B | +0.20 | 4 / 1 / 1 | −4.73 |
| SmolLM2-1.7B | −2.77 | 2 / 0 / 4 | +2.77 |
| Qwen2.5-3B | −9.90 | 2 / 0 / 4 | +2.85 |
| Phi-3.5-mini | +0.65 | 4 / 0 / 2 | −5.37 |

These are unweighted dataset-level mean contrasts, with seed pairing within each
dataset. Diversity helps some generators and harms others. No generator pair
meets the declared automatic quality-comparability band across all diagnostics
even on an individual dataset. Therefore this is evidence of sensitivity to
generator substitution, not of different outcomes at proven equal CFE quality.

See the [cross-generator report](../results/generator_suite/analysis/RESULTS.md),
[downstream CSV](../results/generator_suite/analysis/downstream.csv), and
[recomputed headline statistics](../results/handoff/headline_results.md).

## What can be claimed

The tested directional-selection rule does not reliably recover the value of
real labels. A favorable exploratory screen failed on fresh seeds, and both CoD
and diversity effects depend on the generator and eligibility policy. This is
informative negative and mixed evidence; it does not refute the original GPT-4o
experiment or establish that every diversity method fails.

Seed intervals are conditional on fixed evaluation sets. The six-dataset
comparisons and nominal p-values are exploratory, and repeated baseline settings
are not independent evidence of generator effects. Automatic surface checks and
teacher agreement are not human semantic validation. The pre-existing SST-2
teacher has limited checkpoint-selection provenance.

## Next experiments

A useful next intervention would separate semantic quality from geometric spread:
blinded human CFE assessment, edit-distance/confidence-matched controls, or
selection jointly constrained by target-class balance. Freeze the comparison and
success criterion before evaluating new seeds. The
[extension guide](../docs/EXTENDING.md) explains how to create separate configs,
outputs, and tests without changing this historical record.
