# Generator robustness results

The suite completed on 2026-11-06. It produced 472/480 metric files. The eight
missing files are paired random/diverse multi-CFE conditions that were explicitly
marked infeasible: Qwen2.5-1.5B on SST-2 seed 0, and Phi-3.5 on CoLA seed 1 and
SST-2 seeds 1 and 3. No values were imputed.

## Does CoD survive generator substitution?

At budget 32, the paper reports CoD above KD on all six datasets. Mean CoD minus
KD accuracy in this suite was:

| Generator | Mean delta | Datasets with CoD > KD |
|---|---:|---:|
| Qwen2.5-1.5B | +0.20 points | 4/6 (one tie) |
| SmolLM2-1.7B | -2.77 points | 2/6 |
| Qwen2.5-3B | -9.90 points | 2/6 |
| Phi-3.5-mini | +0.65 points | 4/6 |

Thus the direction and magnitude of the claimed CoD benefit are generator- and
dataset-dependent. This is evidence that the result is not robust to replacing
GPT-4o with these open generators. It is not evidence that the original GPT-4o
result is false.

## Generator diagnostics

Macro averages across datasets:

| Generator | Surface valid | Teacher agrees with target | Normalized edit | Duplicate rate | Token-limit rate |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 93.5% | 61.1% | 0.589 | 5.4% | 0.1% |
| SmolLM2-1.7B | 86.5% | 30.2% | 0.433 | 6.2% | 0.2% |
| Qwen2.5-3B | 88.3% | 42.1% | 0.411 | 11.4% | 0.0% |
| Phi-3.5-mini | 62.2% | 81.7% | 0.473 | 7.8% | 29.1% |

No generator pair met the preregistered automatic comparability band on every
dataset (or even on an individual dataset). Therefore the study supports a
generator-sensitivity claim, but not yet the stronger claim that generators of
demonstrably equivalent CFE quality cause different downstream outcomes. A
blinded human audit is needed for that statement.

## Does directional diversity help?

The refined diverse-8 and random-8 arms used the same eight anchors and final
eligible pools, selecting three CFEs per anchor. Generation started with 16
candidates per anchor; anchors lacking enough eligible candidates could receive
one targeted retry, for at most 32 candidates. Saved Qwen1.5B and Phi pools
include such retries.

| Generator | Diverse minus random | Dataset wins | Dataset-level Wilcoxon p |
|---|---:|---:|---:|
| Qwen2.5-1.5B | -4.73 points | 3/6 | 0.563 |
| SmolLM2-1.7B | +2.77 points | 5/6 | 0.063 |
| Qwen2.5-3B | +2.85 points | 6/6 | 0.031 |
| Phi-3.5-mini | -5.37 points | 2/6 | 0.219 |

These are exploratory, two-sided exact signed-rank tests over six dataset mean
effects. The p values above are unadjusted. Holm adjustment across the four
generator tests gives 0.5625, 0.1875, 0.1250, and 0.4375, respectively; none meets
0.05 after that adjustment. The paired means use only available shared seeds
within each dataset and then weight the six datasets equally.

For Qwen2.5-3B, diverse-8 was 0.83 points below regular CoD on average and beat
regular CoD on IMDB, SST-2, and Sentiment140. It did not consistently rescue the
claim across generator families: diversity helped Qwen3B and SmolLM2 but harmed
Qwen1.5B and Phi-3.5.

## Conclusion

Open-generator substitution breaks the broad robustness of the paper's CoD
advantage. Candidate-direction diversity can partially recover performance for
some generators, with the cleanest result on Qwen2.5-3B, but is itself sensitive
to generator quality and failure mode. The causal story is generator dependence,
not a refutation of the paper's GPT-4o experiment.

## Regenerate these statistics

From the repository root, using the analysis environment:

```bash
python -m diverse_cod.analyze_generator_suite --root . \
  --output results/generator_suite/analysis --section all
python -m diverse_cod.summarize_studies --root . --output results/handoff
```

The first command reads committed metrics and portable candidate diagnostics;
`--section downstream` needs only metrics. The second regenerates the
[headline tables](../../handoff/headline_results.md),
[exact statistics](../../handoff/headline_statistics.json),
[all 36 comparability checks](../../handoff/generator_comparability.csv), and
[presentation figure](../../handoff/figures/generator_contrasts.png).
Full local candidate pools are a fallback when portable diagnostics are absent.
The narrative on this page is maintained manually; the linked statistics are
generated. Qwen1.5B's SST-2 contrast is an exact tie, and the saved Phi duplicate
rate rounds to 7.8%; those reporting corrections do not change any run metrics.
