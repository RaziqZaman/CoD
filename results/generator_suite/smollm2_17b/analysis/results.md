# Diverse-CoD: observed results

Source: `results/generator_suite/smollm2_17b`. Completed metric files: **120**.

Only executed, completed runs appear below. Missing seeds are not imputed. Paper numbers are excluded from these tables.

| Dataset | k | Condition | Real / total | Seeds completed | Accuracy mean ± SD (%) | Macro-F1 | Agreement |
|---|---:|---|---:|---:|---:|---:|---:|
| amazon | 32 | cod | 16 / 32 | 5 | 64.07 ± 10.08 | 0.5932 | 0.6796 |
| amazon | 32 | diverse_8 | 8 / 32 | 5 | 57.52 ± 12.72 | 0.4780 | 0.6319 |
| amazon | 32 | kd | 32 / 32 | 5 | 63.36 ± 9.10 | 0.5905 | 0.6938 |
| amazon | 32 | random_8 | 8 / 32 | 5 | 53.10 ± 7.16 | 0.4067 | 0.5664 |
| cola | 32 | cod | 16 / 32 | 5 | 72.36 ± 2.95 | 0.5327 | 0.7781 |
| cola | 32 | diverse_8 | 8 / 32 | 5 | 70.07 ± 1.06 | 0.4795 | 0.7544 |
| cola | 32 | kd | 32 / 32 | 5 | 70.14 ± 5.00 | 0.6318 | 0.7367 |
| cola | 32 | random_8 | 8 / 32 | 5 | 70.63 ± 2.20 | 0.4756 | 0.7615 |
| imdb | 32 | cod | 16 / 32 | 5 | 77.28 ± 6.59 | 0.7651 | 0.7890 |
| imdb | 32 | diverse_8 | 8 / 32 | 5 | 74.49 ± 9.26 | 0.7345 | 0.7570 |
| imdb | 32 | kd | 32 / 32 | 5 | 84.43 ± 4.48 | 0.8419 | 0.8702 |
| imdb | 32 | random_8 | 8 / 32 | 5 | 72.64 ± 9.09 | 0.7040 | 0.7353 |
| sentiment140 | 32 | cod | 16 / 32 | 5 | 58.16 ± 7.59 | 0.5272 | 0.5794 |
| sentiment140 | 32 | diverse_8 | 8 / 32 | 5 | 61.95 ± 9.66 | 0.5651 | 0.6061 |
| sentiment140 | 32 | kd | 32 / 32 | 5 | 60.00 ± 1.51 | 0.5760 | 0.5833 |
| sentiment140 | 32 | random_8 | 8 / 32 | 5 | 59.00 ± 9.23 | 0.5212 | 0.5788 |
| sst2 | 32 | cod | 16 / 32 | 5 | 61.47 ± 8.08 | 0.5535 | 0.6209 |
| sst2 | 32 | diverse_8 | 8 / 32 | 5 | 61.26 ± 9.75 | 0.5433 | 0.6138 |
| sst2 | 32 | kd | 32 / 32 | 5 | 66.19 ± 5.32 | 0.6429 | 0.6686 |
| sst2 | 32 | random_8 | 8 / 32 | 5 | 56.95 ± 7.13 | 0.4690 | 0.5702 |
| yelp | 32 | cod | 16 / 32 | 5 | 82.04 ± 3.78 | 0.8053 | 0.8280 |
| yelp | 32 | diverse_8 | 8 / 32 | 5 | 80.06 ± 5.33 | 0.7870 | 0.8056 |
| yelp | 32 | kd | 32 / 32 | 5 | 87.87 ± 2.38 | 0.8737 | 0.8844 |
| yelp | 32 | random_8 | 8 / 32 | 5 | 76.40 ± 8.13 | 0.7438 | 0.7668 |

## Paired comparisons

Positive differences favor the condition. Intervals are exploratory 95% Student-t intervals over seeds, shown only with at least five paired runs; they describe training/anchor variability conditional on the fixed evaluation set and generator pools. They do not include all dataset or model uncertainty. Multiple comparisons are not confirmatory tests.

| Dataset | k | Condition − reference | Paired n | Accuracy difference (pp) | 95% interval (pp) |
|---|---:|---|---:|---:|---:|
| amazon | 32 | diverse_8 − cod | 5 | -6.55 | [-17.39, 4.29] |
| amazon | 32 | diverse_8 − random_8 | 5 | 4.42 | [-7.13, 15.98] |
| amazon | 32 | kd − cod | 5 | -0.71 | [-10.64, 9.22] |
| amazon | 32 | random_8 − cod | 5 | -10.97 | [-23.13, 1.18] |
| cola | 32 | diverse_8 − cod | 5 | -2.29 | [-4.93, 0.35] |
| cola | 32 | diverse_8 − random_8 | 5 | -0.56 | [-2.15, 1.03] |
| cola | 32 | kd − cod | 5 | -2.21 | [-10.52, 6.09] |
| cola | 32 | random_8 − cod | 5 | -1.73 | [-4.46, 0.99] |
| imdb | 32 | diverse_8 − cod | 5 | -2.79 | [-13.03, 7.45] |
| imdb | 32 | diverse_8 − random_8 | 5 | 1.85 | [-10.64, 14.34] |
| imdb | 32 | kd − cod | 5 | 7.15 | [-1.67, 15.98] |
| imdb | 32 | random_8 − cod | 5 | -4.64 | [-12.67, 3.39] |
| sentiment140 | 32 | diverse_8 − cod | 5 | 3.79 | [-3.34, 10.92] |
| sentiment140 | 32 | diverse_8 − random_8 | 5 | 2.95 | [-4.19, 10.10] |
| sentiment140 | 32 | kd − cod | 5 | 1.84 | [-8.33, 12.00] |
| sentiment140 | 32 | random_8 − cod | 5 | 0.84 | [-9.39, 11.06] |
| sst2 | 32 | diverse_8 − cod | 5 | -0.21 | [-15.71, 15.30] |
| sst2 | 32 | diverse_8 − random_8 | 5 | 4.31 | [-6.84, 15.46] |
| sst2 | 32 | kd − cod | 5 | 4.72 | [-8.24, 17.69] |
| sst2 | 32 | random_8 − cod | 5 | -4.52 | [-10.50, 1.46] |
| yelp | 32 | diverse_8 − cod | 5 | -1.98 | [-10.90, 6.93] |
| yelp | 32 | diverse_8 − random_8 | 5 | 3.65 | [-4.44, 11.75] |
| yelp | 32 | kd − cod | 5 | 5.83 | [0.58, 11.09] |
| yelp | 32 | random_8 − cod | 5 | -5.64 | [-17.86, 6.59] |

## Label efficiency

The predeclared descriptive target is the observed standard-CoD mean accuracy at the same total budget. The quantity below is the smallest **observed** real-anchor budget whose mean reaches that target. It is not an equivalence test, and sparse points do not justify interpolation or a precise equivalent-budget estimate.
- amazon, k=32: target 64.07%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- cola, k=32: target 72.36%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- imdb, k=32: target 77.28%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- sentiment140, k=32: target 58.16%; smallest observed budget 8 real anchors (diverse_8, random_8); 5 matched seeds.
- sst2, k=32: target 61.47%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- yelp, k=32: target 82.04%; smallest observed budget 16 real anchors (cod); 5 matched seeds.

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
