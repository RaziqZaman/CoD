# Decision-boundary dataset study results

## Result

No dataset in the fixed three-dataset search produced a reproducible case where
regular CoD failed and diverse CoD succeeded. Emotion passed the two-seed screening
threshold, but failed strongly on three untouched confirmation seeds. This is a
negative result, not evidence for diverse CoD.

All accuracies below are percentages. Each student uses a fixed budget of 32
teacher-scored examples. `random-4` and `diverse-4` use 4 real anchors plus 7 CFEs
per anchor; the 8-anchor variants use 3 CFEs per anchor. Paired methods receive the
same eligible pool.

## Two-seed screen

| Dataset | KD | standard CoD | random-8 | diverse-8 | difference | random-4 | diverse-4 | difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AG News | 48.45 | 25.00 | 25.00 | 25.01 | +0.01 | 25.00 | 25.00 | 0.00 |
| Emotion | 34.77 | 24.25 | 24.25 | 31.90 | +7.65 | 24.25 | 34.75 | +10.50 |
| TREC coarse | 30.50 | 16.20 | 16.20 | 16.20 | 0.00 | 16.20 | 16.20 | 0.00 |

The Emotion 4-anchor allocation advanced because +10.50 points exceeded the
predeclared 3-point screen threshold. The gain was already fragile: seed-level
differences were +21.00 and 0.00 points.

## Untouched Emotion confirmation

| Seed | standard CoD | random-4 | diverse-4 | diverse minus random |
|---:|---:|---:|---:|---:|
| 2 | 29.05 | 34.90 | 17.55 | -17.35 |
| 3 | 34.75 | 34.75 | 34.60 | -0.15 |
| 4 | 29.05 | 36.35 | 11.20 | -25.15 |
| **Mean** | **30.95** | **35.33** | **21.12** | **-14.22** |

The paired bootstrap 95% interval for the three confirmation differences is
[-25.15, -0.15] points (200,000 resamples, seed 20261106). Across screening and
confirmation seeds 0–4, the paired effect is -4.33 points with interval
[-18.56, +9.13]. The predeclared success rule therefore fails every relevant
requirement: confirmation direction, pooled interval, and performance relative to
standard CoD.

## Mechanism audit

The geometric intervention did what it was designed to do. On Emotion, selected
mean pairwise angles were higher for diverse selection than random selection on
every seed:

| Seed | random angle (radians) | diverse angle (radians) | accuracy difference |
|---:|---:|---:|---:|
| 0 | 0.904 | 0.960 | +21.00 |
| 1 | 0.893 | 0.951 | 0.00 |
| 2 | 0.807 | 0.818 | -17.35 |
| 3 | 0.840 | 0.935 | -0.15 |
| 4 | 0.916 | 0.962 | -25.15 |

All six teacher classes were represented in both 32-example selections on every
Emotion seed. Thus the confirmation failure is not explained by a missing class,
and greater representation-space angular diversity is not sufficient for better
few-shot distillation. Many students converged near a dominant-class baseline;
this high-variance, low-budget multiclass regime made a two-seed screen particularly
susceptible to false positives.

## Teacher and data quality

Locally trained DeBERTa-v3-base teachers were selected only on development data.
Untouched test accuracy / macro-F1 was 94.92 / 94.92 for AG News, 92.95 / 88.36
for Emotion, and 97.20 / 95.85 for TREC. Dataset source revisions, deduplication,
split hashes, teacher histories, every generation attempt, rejection reason,
teacher logit, representation, selection, prediction, and run status are retained
in the original local `artifacts/boundary_study` working archive and committed
`results/boundary_study` records. The portable
[evidence package](../evidence/README.md) includes dataset/teacher manifests,
qualitative audits, diagnostics, saved predictions, and exact student replay
inputs. Full teacher weights and representation caches are regenerated, not
included in Git. See the [artifact guide](../docs/DATA_AND_ARTIFACTS.md).

## Interpretation

The explored hypothesis was plausible but not supported by these datasets and
this 32-example protocol. The study shows why fresh-seed confirmation matters:
stopping after the screen would have produced an impressive but false +10.5-point
claim. A defensible next experiment would change the intervention itself—for
example, diversity constrained jointly by target-class balance or boundary-normal
uncertainty—and preregister a new study rather than searching these results for a
favorable subgroup.
