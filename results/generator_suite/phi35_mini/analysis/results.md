# Diverse-CoD: observed results

Source: `results/generator_suite/phi35_mini`. Completed metric files: **114**.

Only executed, completed runs appear below. Missing seeds are not imputed. Paper numbers are excluded from these tables.

| Dataset | k | Condition | Real / total | Seeds completed | Accuracy mean ± SD (%) | Macro-F1 | Agreement |
|---|---:|---|---:|---:|---:|---:|---:|
| amazon | 32 | cod | 16 / 32 | 5 | 66.90 ± 14.41 | 0.6219 | 0.7186 |
| amazon | 32 | diverse_8 | 8 / 32 | 5 | 67.26 ± 12.42 | 0.6221 | 0.6690 |
| amazon | 32 | kd | 32 / 32 | 5 | 63.36 ± 9.10 | 0.5905 | 0.6938 |
| amazon | 32 | random_8 | 8 / 32 | 5 | 72.92 ± 10.39 | 0.7077 | 0.7469 |
| cola | 32 | cod | 16 / 32 | 5 | 71.72 ± 3.48 | 0.5020 | 0.7744 |
| cola | 32 | diverse_8 | 8 / 32 | 4 | 70.26 ± 2.18 | 0.4471 | 0.7608 |
| cola | 32 | kd | 32 / 32 | 5 | 70.14 ± 5.00 | 0.6318 | 0.7367 |
| cola | 32 | random_8 | 8 / 32 | 4 | 69.87 ± 1.35 | 0.4346 | 0.7575 |
| imdb | 32 | cod | 16 / 32 | 5 | 80.46 ± 15.27 | 0.7653 | 0.8336 |
| imdb | 32 | diverse_8 | 8 / 32 | 5 | 63.27 ± 15.77 | 0.5172 | 0.6453 |
| imdb | 32 | kd | 32 / 32 | 5 | 84.43 ± 4.48 | 0.8419 | 0.8702 |
| imdb | 32 | random_8 | 8 / 32 | 5 | 82.63 ± 11.25 | 0.8082 | 0.8535 |
| sentiment140 | 32 | cod | 16 / 32 | 5 | 68.30 ± 11.48 | 0.6397 | 0.6685 |
| sentiment140 | 32 | diverse_8 | 8 / 32 | 5 | 59.61 ± 9.68 | 0.5056 | 0.5905 |
| sentiment140 | 32 | kd | 32 / 32 | 5 | 60.00 ± 1.51 | 0.5760 | 0.5833 |
| sentiment140 | 32 | random_8 | 8 / 32 | 5 | 62.34 ± 11.09 | 0.5581 | 0.6234 |
| sst2 | 32 | cod | 16 / 32 | 5 | 59.54 ± 11.09 | 0.5032 | 0.5984 |
| sst2 | 32 | diverse_8 | 8 / 32 | 3 | 58.68 ± 11.69 | 0.4764 | 0.5872 |
| sst2 | 32 | kd | 32 / 32 | 5 | 66.19 ± 5.32 | 0.6429 | 0.6686 |
| sst2 | 32 | random_8 | 8 / 32 | 3 | 66.28 ± 14.11 | 0.5987 | 0.6648 |
| yelp | 32 | cod | 16 / 32 | 5 | 88.99 ± 3.01 | 0.8864 | 0.8968 |
| yelp | 32 | diverse_8 | 8 / 32 | 5 | 88.52 ± 0.97 | 0.8814 | 0.8900 |
| yelp | 32 | kd | 32 / 32 | 5 | 87.87 ± 2.38 | 0.8737 | 0.8844 |
| yelp | 32 | random_8 | 8 / 32 | 5 | 85.78 ± 3.32 | 0.8535 | 0.8608 |

## Paired comparisons

Positive differences favor the condition. Intervals are exploratory 95% Student-t intervals over seeds, shown only with at least five paired runs; they describe training/anchor variability conditional on the fixed evaluation set and generator pools. They do not include all dataset or model uncertainty. Multiple comparisons are not confirmatory tests.

| Dataset | k | Condition − reference | Paired n | Accuracy difference (pp) | 95% interval (pp) |
|---|---:|---|---:|---:|---:|
| amazon | 32 | diverse_8 − cod | 5 | 0.35 | [-10.71, 11.41] |
| amazon | 32 | diverse_8 − random_8 | 5 | -5.66 | [-17.23, 5.90] |
| amazon | 32 | kd − cod | 5 | -3.54 | [-12.57, 5.49] |
| amazon | 32 | random_8 − cod | 5 | 6.02 | [-13.32, 25.36] |
| cola | 32 | diverse_8 − cod | 4 | -0.67 | Unavailable: fewer than five pairs |
| cola | 32 | diverse_8 − random_8 | 4 | 0.38 | Unavailable: fewer than five pairs |
| cola | 32 | kd − cod | 5 | -1.58 | [-8.25, 5.10] |
| cola | 32 | random_8 − cod | 4 | -1.06 | Unavailable: fewer than five pairs |
| imdb | 32 | diverse_8 − cod | 5 | -17.19 | [-37.54, 3.16] |
| imdb | 32 | diverse_8 − random_8 | 5 | -19.36 | [-37.88, -0.84] |
| imdb | 32 | kd − cod | 5 | 3.98 | [-18.24, 26.19] |
| imdb | 32 | random_8 − cod | 5 | 2.17 | [-4.05, 8.39] |
| sentiment140 | 32 | diverse_8 − cod | 5 | -8.69 | [-21.93, 4.55] |
| sentiment140 | 32 | diverse_8 − random_8 | 5 | -2.73 | [-7.89, 2.43] |
| sentiment140 | 32 | kd − cod | 5 | -8.30 | [-22.27, 5.67] |
| sentiment140 | 32 | random_8 − cod | 5 | -5.96 | [-20.62, 8.70] |
| sst2 | 32 | diverse_8 − cod | 3 | 6.65 | Unavailable: fewer than five pairs |
| sst2 | 32 | diverse_8 − random_8 | 3 | -7.61 | Unavailable: fewer than five pairs |
| sst2 | 32 | kd − cod | 5 | 6.65 | [-8.79, 22.09] |
| sst2 | 32 | random_8 − cod | 3 | 14.26 | Unavailable: fewer than five pairs |
| yelp | 32 | diverse_8 − cod | 5 | -0.47 | [-4.96, 4.01] |
| yelp | 32 | diverse_8 − random_8 | 5 | 2.73 | [-0.78, 6.25] |
| yelp | 32 | kd − cod | 5 | -1.12 | [-4.76, 2.53] |
| yelp | 32 | random_8 − cod | 5 | -3.21 | [-9.45, 3.03] |

## Label efficiency

The predeclared descriptive target is the observed standard-CoD mean accuracy at the same total budget. The quantity below is the smallest **observed** real-anchor budget whose mean reaches that target. It is not an equivalence test, and sparse points do not justify interpolation or a precise equivalent-budget estimate.
- amazon, k=32: target 66.90%; smallest observed budget 8 real anchors (diverse_8, random_8); 5 matched seeds.
- cola, k=32: target 71.72%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- imdb, k=32: target 80.46%; smallest observed budget 8 real anchors (random_8); 5 matched seeds.
- sentiment140, k=32: target 68.30%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- sst2, k=32: target 59.54%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- yelp, k=32: target 88.99%; smallest observed budget 16 real anchors (cod); 5 matched seeds.

## Figures and interpretation

Accuracy curves show observed means; connecting lines guide the eye and do not establish interpolation. Error bars, where present, are 95% seed-level t intervals. Real-only controls have different total training budgets. Diversity-versus-gain scatter points are paired by seed and anchor count; repeated points sharing a seed are dependent, so no naive pooled significance test or causal correlation is reported. Check `runs.csv` and `summary.csv` for available edit-distance, confidence, candidate-pool, validity, runtime and VRAM measurements.

![amazon_k32_accuracy_vs_anchors](figures/amazon_k32_accuracy_vs_anchors.png)

![amazon_k32_random_vs_diverse](figures/amazon_k32_random_vs_diverse.png)

![amazon_k32_diversity_vs_gain](figures/amazon_k32_diversity_vs_gain.png)

![cola_k32_accuracy_vs_anchors](figures/cola_k32_accuracy_vs_anchors.png)

![cola_k32_random_vs_diverse](figures/cola_k32_random_vs_diverse.png)

![cola_k32_diversity_vs_gain](figures/cola_k32_diversity_vs_gain.png)

![imdb_k32_accuracy_vs_anchors](figures/imdb_k32_accuracy_vs_anchors.png)

![imdb_k32_random_vs_diverse](figures/imdb_k32_random_vs_diverse.png)

![imdb_k32_diversity_vs_gain](figures/imdb_k32_diversity_vs_gain.png)

![sentiment140_k32_accuracy_vs_anchors](figures/sentiment140_k32_accuracy_vs_anchors.png)

![sentiment140_k32_random_vs_diverse](figures/sentiment140_k32_random_vs_diverse.png)

![sentiment140_k32_diversity_vs_gain](figures/sentiment140_k32_diversity_vs_gain.png)

![sst2_k32_accuracy_vs_anchors](figures/sst2_k32_accuracy_vs_anchors.png)

![sst2_k32_random_vs_diverse](figures/sst2_k32_random_vs_diverse.png)

![sst2_k32_diversity_vs_gain](figures/sst2_k32_diversity_vs_gain.png)

![yelp_k32_accuracy_vs_anchors](figures/yelp_k32_accuracy_vs_anchors.png)

![yelp_k32_random_vs_diverse](figures/yelp_k32_random_vs_diverse.png)

![yelp_k32_diversity_vs_gain](figures/yelp_k32_diversity_vs_gain.png)

## Missing runs and limitations

Expected primary seeds: 0, 1, 2, 3, 4. `summary.csv` lists missing seeds per observed condition. `execution_status_sources.json` preserves runner status records, including failures/infeasibility and conditions with no completed metric file. A one-seed smoke run establishes execution only. Neither lack of statistical significance nor similar point estimates establishes equivalence. Angular representation diversity is a proxy, not a proof of boundary coverage. Automatic teacher flips do not certify human semantic validity.
