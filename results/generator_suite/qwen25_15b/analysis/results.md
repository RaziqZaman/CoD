# Diverse-CoD: observed results

Source: `results/generator_suite/qwen25_15b`. Completed metric files: **118**.

Only executed, completed runs appear below. Missing seeds are not imputed. Paper numbers are excluded from these tables.

| Dataset | k | Condition | Real / total | Seeds completed | Accuracy mean ± SD (%) | Macro-F1 | Agreement |
|---|---:|---|---:|---:|---:|---:|---:|
| amazon | 32 | cod | 16 / 32 | 5 | 70.44 ± 10.52 | 0.6816 | 0.7469 |
| amazon | 32 | diverse_8 | 8 / 32 | 5 | 63.01 ± 14.26 | 0.5539 | 0.6301 |
| amazon | 32 | kd | 32 / 32 | 5 | 63.36 ± 9.10 | 0.5905 | 0.6938 |
| amazon | 32 | random_8 | 8 / 32 | 5 | 74.87 ± 6.09 | 0.7431 | 0.7664 |
| cola | 32 | cod | 16 / 32 | 5 | 70.80 ± 1.97 | 0.4704 | 0.7667 |
| cola | 32 | diverse_8 | 8 / 32 | 5 | 70.91 ± 1.66 | 0.4769 | 0.7659 |
| cola | 32 | kd | 32 / 32 | 5 | 70.14 ± 5.00 | 0.6318 | 0.7367 |
| cola | 32 | random_8 | 8 / 32 | 5 | 69.26 ± 0.13 | 0.4116 | 0.7513 |
| imdb | 32 | cod | 16 / 32 | 5 | 84.69 ± 3.76 | 0.8422 | 0.8741 |
| imdb | 32 | diverse_8 | 8 / 32 | 5 | 83.04 ± 3.82 | 0.8273 | 0.8471 |
| imdb | 32 | kd | 32 / 32 | 5 | 84.43 ± 4.48 | 0.8419 | 0.8702 |
| imdb | 32 | random_8 | 8 / 32 | 5 | 74.35 ± 16.76 | 0.7076 | 0.7557 |
| sentiment140 | 32 | cod | 16 / 32 | 5 | 62.12 ± 9.07 | 0.5550 | 0.6056 |
| sentiment140 | 32 | diverse_8 | 8 / 32 | 5 | 60.95 ± 12.40 | 0.5209 | 0.5916 |
| sentiment140 | 32 | kd | 32 / 32 | 5 | 60.00 ± 1.51 | 0.5760 | 0.5833 |
| sentiment140 | 32 | random_8 | 8 / 32 | 5 | 60.45 ± 12.12 | 0.5134 | 0.5933 |
| sst2 | 32 | cod | 16 / 32 | 5 | 66.19 ± 13.12 | 0.5969 | 0.6663 |
| sst2 | 32 | diverse_8 | 8 / 32 | 4 | 58.14 ± 12.63 | 0.4691 | 0.5843 |
| sst2 | 32 | kd | 32 / 32 | 5 | 66.19 ± 5.32 | 0.6429 | 0.6686 |
| sst2 | 32 | random_8 | 8 / 32 | 4 | 63.82 ± 14.64 | 0.5533 | 0.6428 |
| yelp | 32 | cod | 16 / 32 | 5 | 78.97 ± 17.56 | 0.7755 | 0.7880 |
| yelp | 32 | diverse_8 | 8 / 32 | 5 | 65.80 ± 16.34 | 0.5951 | 0.6550 |
| yelp | 32 | kd | 32 / 32 | 5 | 87.87 ± 2.38 | 0.8737 | 0.8844 |
| yelp | 32 | random_8 | 8 / 32 | 5 | 87.51 ± 2.88 | 0.8725 | 0.8789 |

## Paired comparisons

Positive differences favor the condition. Intervals are exploratory 95% Student-t intervals over seeds, shown only with at least five paired runs; they describe training/anchor variability conditional on the fixed evaluation set and generator pools. They do not include all dataset or model uncertainty. Multiple comparisons are not confirmatory tests.

| Dataset | k | Condition − reference | Paired n | Accuracy difference (pp) | 95% interval (pp) |
|---|---:|---|---:|---:|---:|
| amazon | 32 | diverse_8 − cod | 5 | -7.43 | [-27.57, 12.70] |
| amazon | 32 | diverse_8 − random_8 | 5 | -11.86 | [-37.07, 13.35] |
| amazon | 32 | kd − cod | 5 | -7.08 | [-13.34, -0.82] |
| amazon | 32 | random_8 − cod | 5 | 4.42 | [-11.85, 20.70] |
| cola | 32 | diverse_8 − cod | 5 | 0.12 | [-1.62, 1.85] |
| cola | 32 | diverse_8 − random_8 | 5 | 1.66 | [-0.30, 3.61] |
| cola | 32 | kd − cod | 5 | -0.65 | [-6.25, 4.94] |
| cola | 32 | random_8 − cod | 5 | -1.54 | [-3.84, 0.76] |
| imdb | 32 | diverse_8 − cod | 5 | -1.65 | [-6.05, 2.76] |
| imdb | 32 | diverse_8 − random_8 | 5 | 8.69 | [-9.77, 27.14] |
| imdb | 32 | kd − cod | 5 | -0.25 | [-9.62, 9.11] |
| imdb | 32 | random_8 − cod | 5 | -10.33 | [-30.11, 9.45] |
| sentiment140 | 32 | diverse_8 − cod | 5 | -1.17 | [-22.25, 19.91] |
| sentiment140 | 32 | diverse_8 − random_8 | 5 | 0.50 | [-3.69, 4.70] |
| sentiment140 | 32 | kd − cod | 5 | -2.12 | [-13.75, 9.52] |
| sentiment140 | 32 | random_8 − cod | 5 | -1.67 | [-21.82, 18.48] |
| sst2 | 32 | diverse_8 − cod | 4 | -11.24 | Unavailable: fewer than five pairs |
| sst2 | 32 | diverse_8 − random_8 | 4 | -5.68 | Unavailable: fewer than five pairs |
| sst2 | 32 | kd − cod | 5 | 0.00 | [-18.31, 18.31] |
| sst2 | 32 | random_8 − cod | 4 | -5.56 | Unavailable: fewer than five pairs |
| yelp | 32 | diverse_8 − cod | 5 | -13.17 | [-30.42, 4.08] |
| yelp | 32 | diverse_8 − random_8 | 5 | -21.71 | [-41.56, -1.87] |
| yelp | 32 | kd − cod | 5 | 8.90 | [-11.46, 29.27] |
| yelp | 32 | random_8 − cod | 5 | 8.55 | [-13.52, 30.62] |

## Label efficiency

The predeclared descriptive target is the observed standard-CoD mean accuracy at the same total budget. The quantity below is the smallest **observed** real-anchor budget whose mean reaches that target. It is not an equivalence test, and sparse points do not justify interpolation or a precise equivalent-budget estimate.
- amazon, k=32: target 70.44%; smallest observed budget 8 real anchors (random_8); 5 matched seeds.
- cola, k=32: target 70.80%; smallest observed budget 8 real anchors (diverse_8); 5 matched seeds.
- imdb, k=32: target 84.69%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- sentiment140, k=32: target 62.12%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- sst2, k=32: target 66.19%; smallest observed budget 16 real anchors (cod); 5 matched seeds.
- yelp, k=32: target 78.97%; smallest observed budget 8 real anchors (random_8); 5 matched seeds.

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
