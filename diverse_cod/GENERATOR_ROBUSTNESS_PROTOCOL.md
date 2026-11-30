# Generator robustness protocol

Frozen before inspecting suite outcomes: 2026-11-06.

## Claim

Test whether the low-budget CoD benefit and the relative value of directional
diversity survive substitution of the counterfactual generator among open
instruction-tuned 1.5--3.8B model families.

## Fixed design

- Generators: revision-pinned Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct,
  Qwen2.5-3B-Instruct, and Phi-3.5-mini-instruct, all in NF4.
- Datasets: Amazon Polarity, CoLA, IMDB, SST-2, Yelp, Sentiment140.
- Budget 32 and seeds 0--4, using identical nested-anchor sampling, teachers,
  student architecture, optimizer, prompts, and sampling parameters.
- Conditions: KD (32 originals), regular CoD (16 originals plus one CFE each),
  random-8 (8 originals plus three randomly selected CFEs each), and diverse-8
  (the same anchors and candidate pools, selecting three CFEs by max-min teacher
  representation direction). Every condition has 32 student examples.
- Each CFE anchor receives 16 initial generated candidates. A targeted retry can
  increase this to 32. Random-8 and diverse-8 see the identical final eligible
  pool. Requested counterfactual labels provide the
  main paper-style supervision; frozen-teacher agreement remains diagnostic.

## Generator-quality reporting

Report surface-valid yield, requested-label teacher agreement, token-limit
rate, normalized edit distance, and duplicate rate per generator and dataset.
Do not call two generators comparable based only on downstream accuracy.
As a practical automatic comparability band, flag differences exceeding five
percentage points in surface-valid yield or teacher agreement, or 0.10 in mean
normalized edit distance. This is a diagnostic band, not an equivalence test.

## Analysis

Report all generators and datasets. Primary contrasts are CoD minus KD and
diverse-8 minus its matched random-8 control, paired by dataset and seed. Also
report diverse-8 minus regular CoD. No generator or dataset is dropped because
of an unfavorable result; infeasibility and majority-class collapse are results.

## Executed scope and handoff

There are 472/480 completed metric records; eight paired random/diverse cells
are infeasible. The [results report](../results/generator_suite/analysis/RESULTS.md)
and [generated catalog](../results/handoff/headline_results.md) account for all
conditions, including ties. The handoff analysis reports nominal Wilcoxon
p-values and Holm-adjusted values across the four generators; none passes .05
after that correction. These are exploratory comparisons.

Compact candidate diagnostics are included in the
[evidence package](../evidence/README.md), so quality summaries can be regenerated
without the original working pools. See [commands](../reports/reproducibility.md).
