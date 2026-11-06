# Diverse-CoD: observed results

Source: `results/primary`. Completed metric files: **43**.

Only executed, completed runs appear below. Missing seeds are not imputed. Paper numbers are excluded from these tables.

| Dataset | k | Condition | Real / total | Seeds completed | Accuracy mean ± SD (%) | Macro-F1 | Agreement |
|---|---:|---|---:|---:|---:|---:|---:|
| sst2 | 32 | cod | 16 / 32 | 5 | 70.55 ± 10.12 | 0.6792 | 0.7135 |
| sst2 | 32 | diverse_4 | 4 / 32 | 5 | 58.12 ± 6.22 | 0.5345 | 0.5846 |
| sst2 | 32 | diverse_8 | 8 / 32 | 4 | 64.71 ± 11.90 | 0.5869 | 0.6511 |
| sst2 | 32 | kd | 32 / 32 | 5 | 65.67 ± 6.19 | 0.6275 | 0.6651 |
| sst2 | 32 | random_4 | 4 / 32 | 5 | 60.87 ± 7.69 | 0.5585 | 0.6135 |
| sst2 | 32 | random_8 | 8 / 32 | 4 | 64.71 ± 11.31 | 0.5869 | 0.6522 |
| sst2 | 32 | real_16 | 16 / 16 | 5 | 62.82 ± 7.70 | 0.5898 | 0.6321 |
| sst2 | 32 | real_4 | 4 / 4 | 5 | 56.58 ± 3.89 | 0.5170 | 0.5706 |
| sst2 | 32 | real_8 | 8 / 8 | 5 | 59.29 ± 3.57 | 0.5363 | 0.5945 |

## Paired comparisons

Positive differences favor the condition. Intervals are exploratory 95% Student-t intervals over seeds, shown only with at least five paired runs; they describe training/anchor variability conditional on the fixed evaluation set and generator pools. They do not include all dataset or model uncertainty. Multiple comparisons are not confirmatory tests.

| Dataset | k | Condition − reference | Paired n | Accuracy difference (pp) | 95% interval (pp) |
|---|---:|---|---:|---:|---:|
| sst2 | 32 | diverse_4 − cod | 5 | -12.43 | [-30.90, 6.04] |
| sst2 | 32 | diverse_4 − random_4 | 5 | -2.75 | [-5.13, -0.38] |
| sst2 | 32 | diverse_8 − cod | 4 | -2.87 | Unavailable: fewer than five pairs |
| sst2 | 32 | diverse_8 − random_8 | 4 | 0.00 | Unavailable: fewer than five pairs |
| sst2 | 32 | kd − cod | 5 | -4.89 | [-18.23, 8.46] |
| sst2 | 32 | random_4 − cod | 5 | -9.68 | [-29.09, 9.73] |
| sst2 | 32 | random_8 − cod | 4 | -2.87 | Unavailable: fewer than five pairs |
| sst2 | 32 | real_16 − cod | 5 | -7.73 | [-24.66, 9.20] |
| sst2 | 32 | real_4 − cod | 5 | -13.97 | [-29.55, 1.62] |
| sst2 | 32 | real_8 − cod | 5 | -11.26 | [-23.80, 1.28] |

## Label efficiency

The predeclared descriptive target is the observed standard-CoD mean accuracy at the same total budget. The quantity below is the smallest **observed** real-anchor budget whose mean reaches that target. It is not an equivalence test, and sparse points do not justify interpolation or a precise equivalent-budget estimate.
- sst2, k=32: target 70.55%; smallest observed budget 16 real anchors (cod); 5 matched seeds.

## Figures and interpretation

Accuracy curves show observed means; connecting lines guide the eye and do not establish interpolation. Error bars, where present, are 95% seed-level t intervals. Real-only controls have different total training budgets. Diversity-versus-gain scatter points are paired by seed and anchor count; repeated points sharing a seed are dependent, so no naive pooled significance test or causal correlation is reported. Check `runs.csv` and `summary.csv` for available edit-distance, confidence, candidate-pool, validity, runtime and VRAM measurements.

![sst2_k32_accuracy_vs_anchors](figures/sst2_k32_accuracy_vs_anchors.png)

![sst2_k32_random_vs_diverse](figures/sst2_k32_random_vs_diverse.png)

![sst2_k32_diversity_vs_gain](figures/sst2_k32_diversity_vs_gain.png)

## Missing runs and limitations

Expected primary seeds: 0, 1, 2, 3, 4. `summary.csv` lists missing seeds per observed condition. `execution_status_sources.json` preserves runner status records, including failures/infeasibility and conditions with no completed metric file. A one-seed smoke run establishes execution only. Neither lack of statistical significance nor similar point estimates establishes equivalence. Angular representation diversity is a proxy, not a proof of boundary coverage. Automatic teacher flips do not certify human semantic validity.
