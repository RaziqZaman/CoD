# Diverse-CoD: observed results

Source: `results/paper_reproduction`. Completed metric files: **180**.

Only executed, completed runs appear below. Missing seeds are not imputed. Paper numbers are excluded from these tables.

| Dataset | k | Condition | Real / total | Seeds completed | Accuracy mean ± SD (%) | Macro-F1 | Agreement |
|---|---:|---|---:|---:|---:|---:|---:|
| amazon | 32 | cod | 16 / 32 | 5 | 64.25 ± 11.03 | 0.6023 | 0.7027 |
| amazon | 32 | diverse_4 | 4 / 32 | 5 | 53.10 ± 3.70 | 0.3978 | 0.5062 |
| amazon | 32 | diverse_8 | 8 / 32 | 5 | 63.54 ± 6.18 | 0.5903 | 0.6319 |
| amazon | 32 | kd | 32 / 32 | 5 | 63.72 ± 8.67 | 0.5947 | 0.6938 |
| amazon | 32 | random_4 | 4 / 32 | 5 | 53.10 ± 4.10 | 0.3890 | 0.4991 |
| amazon | 32 | random_8 | 8 / 32 | 5 | 63.36 ± 10.31 | 0.5655 | 0.5982 |
| cola | 32 | cod | 16 / 32 | 5 | 71.45 ± 3.11 | 0.4923 | 0.7717 |
| cola | 32 | diverse_4 | 4 / 32 | 5 | 69.28 ± 0.13 | 0.4122 | 0.7515 |
| cola | 32 | diverse_8 | 8 / 32 | 5 | 70.88 ± 2.06 | 0.4742 | 0.7663 |
| cola | 32 | kd | 32 / 32 | 5 | 70.03 ± 4.95 | 0.6310 | 0.7351 |
| cola | 32 | random_4 | 4 / 32 | 5 | 69.32 ± 0.26 | 0.4141 | 0.7507 |
| cola | 32 | random_8 | 8 / 32 | 5 | 69.34 ± 0.30 | 0.4142 | 0.7517 |
| imdb | 32 | cod | 16 / 32 | 5 | 78.93 ± 8.23 | 0.7850 | 0.7977 |
| imdb | 32 | diverse_4 | 4 / 32 | 5 | 55.54 ± 9.53 | 0.4515 | 0.5511 |
| imdb | 32 | diverse_8 | 8 / 32 | 5 | 65.55 ± 18.82 | 0.5946 | 0.6539 |
| imdb | 32 | kd | 32 / 32 | 5 | 84.43 ± 4.46 | 0.8419 | 0.8702 |
| imdb | 32 | random_4 | 4 / 32 | 5 | 61.74 ± 17.02 | 0.5365 | 0.6171 |
| imdb | 32 | random_8 | 8 / 32 | 5 | 60.66 ± 18.53 | 0.5251 | 0.6032 |
| sentiment140 | 32 | cod | 16 / 32 | 5 | 55.93 ± 5.10 | 0.4739 | 0.5538 |
| sentiment140 | 32 | diverse_4 | 4 / 32 | 5 | 51.92 ± 5.40 | 0.3896 | 0.5304 |
| sentiment140 | 32 | diverse_8 | 8 / 32 | 5 | 51.92 ± 3.31 | 0.3851 | 0.5270 |
| sentiment140 | 32 | kd | 32 / 32 | 5 | 60.00 ± 1.51 | 0.5760 | 0.5833 |
| sentiment140 | 32 | random_4 | 4 / 32 | 5 | 52.03 ± 5.95 | 0.3903 | 0.5337 |
| sentiment140 | 32 | random_8 | 8 / 32 | 5 | 52.42 ± 5.03 | 0.3934 | 0.5265 |
| sst2 | 32 | cod | 16 / 32 | 5 | 49.66 ± 1.28 | 0.3415 | 0.4977 |
| sst2 | 32 | diverse_4 | 4 / 32 | 5 | 51.47 ± 4.38 | 0.3750 | 0.5140 |
| sst2 | 32 | diverse_8 | 8 / 32 | 5 | 50.69 ± 2.67 | 0.3542 | 0.5076 |
| sst2 | 32 | kd | 32 / 32 | 5 | 66.19 ± 5.32 | 0.6429 | 0.6686 |
| sst2 | 32 | random_4 | 4 / 32 | 5 | 50.64 ± 2.59 | 0.3566 | 0.5062 |
| sst2 | 32 | random_8 | 8 / 32 | 5 | 55.78 ± 10.50 | 0.4435 | 0.5603 |
| yelp | 32 | cod | 16 / 32 | 5 | 64.98 ± 21.30 | 0.6092 | 0.6434 |
| yelp | 32 | diverse_4 | 4 / 32 | 5 | 47.08 ± 14.14 | 0.3825 | 0.4601 |
| yelp | 32 | diverse_8 | 8 / 32 | 5 | 47.68 ± 10.30 | 0.4014 | 0.4657 |
| yelp | 32 | kd | 32 / 32 | 5 | 87.87 ± 2.38 | 0.8737 | 0.8844 |
| yelp | 32 | random_4 | 4 / 32 | 5 | 46.17 ± 12.75 | 0.3713 | 0.4513 |
| yelp | 32 | random_8 | 8 / 32 | 5 | 40.19 ± 0.00 | 0.2867 | 0.3901 |

## Paired comparisons

Positive differences favor the condition. Intervals are exploratory 95% Student-t intervals over seeds, shown only with at least five paired runs; they describe training/anchor variability conditional on the fixed evaluation set and generator pools. They do not include all dataset or model uncertainty. Multiple comparisons are not confirmatory tests.

| Dataset | k | Condition − reference | Paired n | Accuracy difference (pp) | 95% interval (pp) |
|---|---:|---|---:|---:|---:|
| amazon | 32 | diverse_4 − cod | 5 | -11.15 | [-23.30, 1.00] |
| amazon | 32 | diverse_4 − random_4 | 5 | 0.00 | [-2.80, 2.80] |
| amazon | 32 | diverse_8 − cod | 5 | -0.71 | [-20.57, 19.15] |
| amazon | 32 | diverse_8 − random_8 | 5 | 0.18 | [-6.43, 6.79] |
| amazon | 32 | kd − cod | 5 | -0.53 | [-9.68, 8.62] |
| amazon | 32 | random_4 − cod | 5 | -11.15 | [-22.21, -0.09] |
| amazon | 32 | random_8 − cod | 5 | -0.88 | [-22.68, 20.91] |
| cola | 32 | diverse_4 − cod | 5 | -2.18 | [-5.97, 1.62] |
| cola | 32 | diverse_4 − random_4 | 5 | -0.04 | [-0.22, 0.14] |
| cola | 32 | diverse_8 − cod | 5 | -0.58 | [-1.99, 0.83] |
| cola | 32 | diverse_8 − random_8 | 5 | 1.54 | [-0.89, 3.97] |
| cola | 32 | kd − cod | 5 | -1.42 | [-7.73, 4.88] |
| cola | 32 | random_4 − cod | 5 | -2.14 | [-5.84, 1.57] |
| cola | 32 | random_8 − cod | 5 | -2.12 | [-5.80, 1.56] |
| imdb | 32 | diverse_4 − cod | 5 | -23.38 | [-29.73, -17.03] |
| imdb | 32 | diverse_4 − random_4 | 5 | -6.19 | [-16.63, 4.24] |
| imdb | 32 | diverse_8 − cod | 5 | -13.37 | [-30.18, 3.43] |
| imdb | 32 | diverse_8 − random_8 | 5 | 4.89 | [-4.08, 13.86] |
| imdb | 32 | kd − cod | 5 | 5.51 | [-6.92, 17.94] |
| imdb | 32 | random_4 − cod | 5 | -17.19 | [-29.81, -4.57] |
| imdb | 32 | random_8 − cod | 5 | -18.26 | [-33.51, -3.02] |
| sentiment140 | 32 | diverse_4 − cod | 5 | -4.01 | [-15.42, 7.39] |
| sentiment140 | 32 | diverse_4 − random_4 | 5 | -0.11 | [-0.98, 0.76] |
| sentiment140 | 32 | diverse_8 − cod | 5 | -4.01 | [-12.63, 4.61] |
| sentiment140 | 32 | diverse_8 − random_8 | 5 | -0.50 | [-5.93, 4.93] |
| sentiment140 | 32 | kd − cod | 5 | 4.07 | [-2.50, 10.63] |
| sentiment140 | 32 | random_4 − cod | 5 | -3.90 | [-16.07, 8.27] |
| sentiment140 | 32 | random_8 − cod | 5 | -3.51 | [-11.06, 4.04] |
| sst2 | 32 | diverse_4 − cod | 5 | 1.81 | [-2.07, 5.70] |
| sst2 | 32 | diverse_4 − random_4 | 5 | 0.83 | [-1.47, 3.12] |
| sst2 | 32 | diverse_8 − cod | 5 | 1.03 | [-2.61, 4.67] |
| sst2 | 32 | diverse_8 − random_8 | 5 | -5.09 | [-17.14, 6.95] |
| sst2 | 32 | kd − cod | 5 | 16.54 | [10.07, 23.01] |
| sst2 | 32 | random_4 − cod | 5 | 0.99 | [-0.78, 2.75] |
| sst2 | 32 | random_8 − cod | 5 | 6.12 | [-5.46, 17.71] |
| yelp | 32 | diverse_4 − cod | 5 | -17.90 | [-44.09, 8.30] |
| yelp | 32 | diverse_4 − random_4 | 5 | 0.91 | [-0.90, 2.71] |
| yelp | 32 | diverse_8 − cod | 5 | -17.30 | [-49.30, 14.71] |
| yelp | 32 | diverse_8 − random_8 | 5 | 7.49 | [-5.30, 20.29] |
| yelp | 32 | kd − cod | 5 | 22.89 | [-3.40, 49.19] |
| yelp | 32 | random_4 − cod | 5 | -18.80 | [-44.71, 7.10] |
| yelp | 32 | random_8 − cod | 5 | -24.79 | [-51.24, 1.66] |

## Label efficiency

The predeclared descriptive target is the observed standard-CoD mean accuracy at the same total budget. The quantity below is the smallest **observed** real-anchor budget whose mean reaches that target. It is not an equivalence test, and sparse points do not justify interpolation or a precise equivalent-budget estimate.
- amazon, k=32: target 64.25%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- cola, k=32: target 71.45%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- imdb, k=32: target 78.93%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- sentiment140, k=32: target 55.93%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- sst2, k=32: target 49.66%; smallest observed budget 4 real anchors (diverse_4, random_4); 5 matched seeds.
- yelp, k=32: target 64.98%; smallest observed budget 16 real anchors (cod); 5 matched seeds.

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
