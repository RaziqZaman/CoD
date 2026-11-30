# Diverse-CoD: observed results

Source: `results/generator_suite/qwen25_3b`. Completed metric files: **120**.

Only executed, completed runs appear below. Missing seeds are not imputed. Paper numbers are excluded from these tables.

| Dataset | k | Condition | Real / total | Seeds completed | Accuracy mean ± SD (%) | Macro-F1 | Agreement |
|---|---:|---|---:|---:|---:|---:|---:|
| amazon | 32 | cod | 16 / 32 | 5 | 67.79 ± 9.98 | 0.6389 | 0.7027 |
| amazon | 32 | diverse_8 | 8 / 32 | 5 | 64.42 ± 3.98 | 0.6070 | 0.6478 |
| amazon | 32 | kd | 32 / 32 | 5 | 63.36 ± 9.10 | 0.5905 | 0.6938 |
| amazon | 32 | random_8 | 8 / 32 | 5 | 61.95 ± 11.57 | 0.5319 | 0.5841 |
| cola | 32 | cod | 16 / 32 | 5 | 71.93 ± 3.58 | 0.5060 | 0.7765 |
| cola | 32 | diverse_8 | 8 / 32 | 5 | 71.61 ± 2.40 | 0.5304 | 0.7679 |
| cola | 32 | kd | 32 / 32 | 5 | 70.14 ± 5.00 | 0.6318 | 0.7367 |
| cola | 32 | random_8 | 8 / 32 | 5 | 69.64 ± 0.84 | 0.4315 | 0.7544 |
| imdb | 32 | cod | 16 / 32 | 5 | 65.85 ± 18.69 | 0.5971 | 0.6587 |
| imdb | 32 | diverse_8 | 8 / 32 | 5 | 69.46 ± 17.14 | 0.6529 | 0.6976 |
| imdb | 32 | kd | 32 / 32 | 5 | 84.43 ± 4.48 | 0.8419 | 0.8702 |
| imdb | 32 | random_8 | 8 / 32 | 5 | 64.34 ± 15.58 | 0.5903 | 0.6382 |
| sentiment140 | 32 | cod | 16 / 32 | 5 | 55.93 ± 6.31 | 0.4726 | 0.5616 |
| sentiment140 | 32 | diverse_8 | 8 / 32 | 5 | 57.72 ± 6.75 | 0.4978 | 0.5838 |
| sentiment140 | 32 | kd | 32 / 32 | 5 | 60.00 ± 1.51 | 0.5760 | 0.5833 |
| sentiment140 | 32 | random_8 | 8 / 32 | 5 | 54.26 ± 8.00 | 0.4243 | 0.5604 |
| sst2 | 32 | cod | 16 / 32 | 5 | 53.92 ± 9.13 | 0.4155 | 0.5422 |
| sst2 | 32 | diverse_8 | 8 / 32 | 5 | 57.25 ± 12.70 | 0.4611 | 0.5741 |
| sst2 | 32 | kd | 32 / 32 | 5 | 66.19 ± 5.32 | 0.6429 | 0.6686 |
| sst2 | 32 | random_8 | 8 / 32 | 5 | 54.15 ± 8.94 | 0.4187 | 0.5463 |
| yelp | 32 | cod | 16 / 32 | 5 | 57.18 ± 23.32 | 0.5023 | 0.5643 |
| yelp | 32 | diverse_8 | 8 / 32 | 5 | 47.17 ± 5.78 | 0.4065 | 0.4605 |
| yelp | 32 | kd | 32 / 32 | 5 | 87.87 ± 2.38 | 0.8737 | 0.8844 |
| yelp | 32 | random_8 | 8 / 32 | 5 | 46.20 ± 13.45 | 0.3698 | 0.4519 |

## Paired comparisons

Positive differences favor the condition. Intervals are exploratory 95% Student-t intervals over seeds, shown only with at least five paired runs; they describe training/anchor variability conditional on the fixed evaluation set and generator pools. They do not include all dataset or model uncertainty. Multiple comparisons are not confirmatory tests.

| Dataset | k | Condition − reference | Paired n | Accuracy difference (pp) | 95% interval (pp) |
|---|---:|---|---:|---:|---:|
| amazon | 32 | diverse_8 − cod | 5 | -3.36 | [-19.54, 12.81] |
| amazon | 32 | diverse_8 − random_8 | 5 | 2.48 | [-9.44, 14.40] |
| amazon | 32 | kd − cod | 5 | -4.42 | [-12.12, 3.27] |
| amazon | 32 | random_8 − cod | 5 | -5.84 | [-24.29, 12.61] |
| cola | 32 | diverse_8 − cod | 5 | -0.33 | [-2.62, 1.96] |
| cola | 32 | diverse_8 − random_8 | 5 | 1.96 | [-0.35, 4.28] |
| cola | 32 | kd − cod | 5 | -1.79 | [-8.97, 5.39] |
| cola | 32 | random_8 − cod | 5 | -2.29 | [-5.99, 1.41] |
| imdb | 32 | diverse_8 − cod | 5 | 3.61 | [-19.97, 27.19] |
| imdb | 32 | diverse_8 − random_8 | 5 | 5.12 | [-19.15, 29.39] |
| imdb | 32 | kd − cod | 5 | 18.58 | [-8.29, 45.46] |
| imdb | 32 | random_8 − cod | 5 | -1.51 | [-18.02, 15.00] |
| sentiment140 | 32 | diverse_8 − cod | 5 | 1.78 | [-6.37, 9.94] |
| sentiment140 | 32 | diverse_8 − random_8 | 5 | 3.45 | [-13.89, 20.80] |
| sentiment140 | 32 | kd − cod | 5 | 4.07 | [-5.48, 13.61] |
| sentiment140 | 32 | random_8 − cod | 5 | -1.67 | [-17.50, 14.16] |
| sst2 | 32 | diverse_8 − cod | 5 | 3.33 | [-18.45, 25.10] |
| sst2 | 32 | diverse_8 − random_8 | 5 | 3.10 | [-18.50, 24.69] |
| sst2 | 32 | kd − cod | 5 | 12.27 | [-0.52, 25.06] |
| sst2 | 32 | random_8 − cod | 5 | 0.23 | [-0.67, 1.12] |
| yelp | 32 | diverse_8 − cod | 5 | -10.00 | [-39.60, 19.59] |
| yelp | 32 | diverse_8 − random_8 | 5 | 0.97 | [-18.51, 20.45] |
| yelp | 32 | kd − cod | 5 | 30.70 | [1.84, 59.55] |
| yelp | 32 | random_8 − cod | 5 | -10.97 | [-35.08, 13.13] |

## Label efficiency

The predeclared descriptive target is the observed standard-CoD mean accuracy at the same total budget. The quantity below is the smallest **observed** real-anchor budget whose mean reaches that target. It is not an equivalence test, and sparse points do not justify interpolation or a precise equivalent-budget estimate.
- amazon, k=32: target 67.79%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- cola, k=32: target 71.93%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- imdb, k=32: target 65.85%; smallest observed budget 8 real anchors (diverse_8); 5 matched seeds.
- sentiment140, k=32: target 55.93%; smallest observed budget 8 real anchors (diverse_8); 5 matched seeds.
- sst2, k=32: target 53.92%; smallest observed budget 8 real anchors (diverse_8, random_8); 5 matched seeds.
- yelp, k=32: target 57.18%; smallest observed budget 16 real anchors (cod); 5 matched seeds.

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
