# Diverse-CoD: observed results

Source: `results/boundary_study`. Completed metric files: **45**.

Only executed, completed runs appear below. Missing seeds are not imputed. Paper numbers are excluded from these tables.

| Dataset | k | Condition | Real / total | Seeds completed | Accuracy mean ± SD (%) | Macro-F1 | Agreement |
|---|---:|---|---:|---:|---:|---:|---:|
| ag_news | 32 | cod | 16 / 32 | 2 | 25.00 ± 0.00 | 0.1000 | 0.2496 |
| ag_news | 32 | diverse_4 | 4 / 32 | 2 | 25.00 ± 0.00 | 0.1000 | 0.2496 |
| ag_news | 32 | diverse_8 | 8 / 32 | 2 | 25.01 ± 0.01 | 0.1001 | 0.2497 |
| ag_news | 32 | kd | 32 / 32 | 2 | 48.45 ± 12.90 | 0.4220 | 0.4826 |
| ag_news | 32 | random_4 | 4 / 32 | 2 | 25.00 ± 0.00 | 0.1000 | 0.2496 |
| ag_news | 32 | random_8 | 8 / 32 | 2 | 25.00 ± 0.00 | 0.1000 | 0.2496 |
| emotion | 32 | cod | 16 / 32 | 5 | 28.27 ± 8.60 | 0.0725 | 0.2759 |
| emotion | 32 | diverse_4 | 4 / 32 | 5 | 26.57 ± 11.36 | 0.0937 | 0.2577 |
| emotion | 32 | diverse_8 | 8 / 32 | 2 | 31.90 ± 4.03 | 0.0805 | 0.3073 |
| emotion | 32 | kd | 32 / 32 | 2 | 34.77 ± 0.04 | 0.0863 | 0.3337 |
| emotion | 32 | random_4 | 4 / 32 | 5 | 30.90 ± 9.61 | 0.0920 | 0.3012 |
| emotion | 32 | random_8 | 8 / 32 | 2 | 24.25 ± 14.85 | 0.0631 | 0.2420 |
| trec | 32 | cod | 16 / 32 | 2 | 16.20 ± 0.00 | 0.0465 | 0.1620 |
| trec | 32 | diverse_4 | 4 / 32 | 2 | 16.20 ± 0.00 | 0.0465 | 0.1620 |
| trec | 32 | diverse_8 | 8 / 32 | 2 | 16.20 ± 0.00 | 0.0465 | 0.1620 |
| trec | 32 | kd | 32 / 32 | 2 | 30.50 ± 13.72 | 0.1561 | 0.2980 |
| trec | 32 | random_4 | 4 / 32 | 2 | 16.20 ± 0.00 | 0.0465 | 0.1620 |
| trec | 32 | random_8 | 8 / 32 | 2 | 16.20 ± 0.00 | 0.0465 | 0.1620 |

## Paired comparisons

Positive differences favor the condition. Intervals are exploratory 95% Student-t intervals over seeds, shown only with at least five paired runs; they describe training/anchor variability conditional on the fixed evaluation set and generator pools. They do not include all dataset or model uncertainty. Multiple comparisons are not confirmatory tests.

| Dataset | k | Condition − reference | Paired n | Accuracy difference (pp) | 95% interval (pp) |
|---|---:|---|---:|---:|---:|
| ag_news | 32 | diverse_4 − cod | 2 | 0.00 | Unavailable: fewer than five pairs |
| ag_news | 32 | diverse_4 − random_4 | 2 | 0.00 | Unavailable: fewer than five pairs |
| ag_news | 32 | diverse_8 − cod | 2 | 0.01 | Unavailable: fewer than five pairs |
| ag_news | 32 | diverse_8 − random_8 | 2 | 0.01 | Unavailable: fewer than five pairs |
| ag_news | 32 | kd − cod | 2 | 23.45 | Unavailable: fewer than five pairs |
| ag_news | 32 | random_4 − cod | 2 | 0.00 | Unavailable: fewer than five pairs |
| ag_news | 32 | random_8 − cod | 2 | 0.00 | Unavailable: fewer than five pairs |
| emotion | 32 | diverse_4 − cod | 5 | -1.70 | [-20.09, 16.69] |
| emotion | 32 | diverse_4 − random_4 | 5 | -4.33 | [-26.55, 17.89] |
| emotion | 32 | diverse_8 − cod | 2 | 7.65 | Unavailable: fewer than five pairs |
| emotion | 32 | diverse_8 − random_8 | 2 | 7.65 | Unavailable: fewer than five pairs |
| emotion | 32 | kd − cod | 2 | 10.52 | Unavailable: fewer than five pairs |
| emotion | 32 | random_4 − cod | 5 | 2.63 | [-1.89, 7.15] |
| emotion | 32 | random_8 − cod | 2 | 0.00 | Unavailable: fewer than five pairs |
| trec | 32 | diverse_4 − cod | 2 | 0.00 | Unavailable: fewer than five pairs |
| trec | 32 | diverse_4 − random_4 | 2 | 0.00 | Unavailable: fewer than five pairs |
| trec | 32 | diverse_8 − cod | 2 | 0.00 | Unavailable: fewer than five pairs |
| trec | 32 | diverse_8 − random_8 | 2 | 0.00 | Unavailable: fewer than five pairs |
| trec | 32 | kd − cod | 2 | 14.30 | Unavailable: fewer than five pairs |
| trec | 32 | random_4 − cod | 2 | 0.00 | Unavailable: fewer than five pairs |
| trec | 32 | random_8 − cod | 2 | 0.00 | Unavailable: fewer than five pairs |

## Label efficiency

The predeclared descriptive target is the observed standard-CoD mean accuracy at the same total budget. The quantity below is the smallest **observed** real-anchor budget whose mean reaches that target. It is not an equivalence test, and sparse points do not justify interpolation or a precise equivalent-budget estimate.
- ag_news, k=32: target 25.00%; smallest observed budget 4 real anchors (diverse_4, random_4); 2 matched seeds.
- emotion, k=32: target 28.27%; smallest observed budget 4 real anchors (random_4); 5 matched seeds.
- trec, k=32: target 16.20%; smallest observed budget 4 real anchors (diverse_4, random_4); 2 matched seeds.

## Figures and interpretation

Accuracy curves show observed means; connecting lines guide the eye and do not establish interpolation. Error bars, where present, are 95% seed-level t intervals. Real-only controls have different total training budgets. Diversity-versus-gain scatter points are paired by seed and anchor count; repeated points sharing a seed are dependent, so no naive pooled significance test or causal correlation is reported. Check `runs.csv` and `summary.csv` for available edit-distance, confidence, candidate-pool, validity, runtime and VRAM measurements.

![ag_news_k32_accuracy_vs_anchors](figures/ag_news_k32_accuracy_vs_anchors.png)

![ag_news_k32_random_vs_diverse](figures/ag_news_k32_random_vs_diverse.png)

![ag_news_k32_diversity_vs_gain](figures/ag_news_k32_diversity_vs_gain.png)

![emotion_k32_accuracy_vs_anchors](figures/emotion_k32_accuracy_vs_anchors.png)

![emotion_k32_random_vs_diverse](figures/emotion_k32_random_vs_diverse.png)

![emotion_k32_diversity_vs_gain](figures/emotion_k32_diversity_vs_gain.png)

![trec_k32_accuracy_vs_anchors](figures/trec_k32_accuracy_vs_anchors.png)

![trec_k32_random_vs_diverse](figures/trec_k32_random_vs_diverse.png)

![trec_k32_diversity_vs_gain](figures/trec_k32_diversity_vs_gain.png)

## Missing runs and limitations

Expected primary seeds: 0, 1, 2, 3, 4. `summary.csv` lists missing seeds per observed condition. `execution_status_sources.json` preserves runner status records, including failures/infeasibility and conditions with no completed metric file. A one-seed smoke run establishes execution only. Neither lack of statistical significance nor similar point estimates establishes equivalence. Angular representation diversity is a proxy, not a proof of boundary coverage. Automatic teacher flips do not certify human semantic validity.
