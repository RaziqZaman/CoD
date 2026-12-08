# Diverse-CoD: project handoff

> **Updated experiment coverage — December 7, 2026.** The original handoff below
> is preserved. Its four-study table, 740-record count, and linked narrative/replay
> guides describe the November 30 snapshot. The [extended findings](#december-7-experiment-update)
> add the global-selection, single-output, and 10-/30-seed studies, including
> conditional positive results, failed conditions, and current reproduction limits.
> This is an extended working draft for the final two-page README.

This branch studies whether **directionally diverse counterfactual explanations
(CFEs) improve few-shot knowledge distillation**. It extends the original CoD
implementation with local generation, teacher checks, matched random/diverse
selection, saved experiment records, and reproducible analysis.

**Main finding:** directional diversity is not a dependable substitute for real
labels in these experiments. The initial SST-2 study found no benefit; a promising
multiclass screen failed on fresh seeds; and later six-dataset studies show strong
dependence on the generator and the CFE-label policy.

## Start here

| What you want to do | Read |
|---|---|
| Understand the question, method, and findings | [Research report](reports/research_report.md) |
| See all studies and results | [Experiment guide](docs/EXPERIMENTS.md), [generated results catalog](results/handoff/headline_results.md) |
| Verify results or rerun experiments | [Reproduction guide](reports/reproducibility.md) |
| Understand data, labels, and included evidence | [Data and artifacts](docs/DATA_AND_ARTIFACTS.md) |
| Add a method, generator, dataset, or budget | [Extension guide](docs/EXTENDING.md) |
| Build a presentation | [12-minute outline and evidence map](reports/presentation_outline.md), [slide-ready Markdown](presentation/slides.md) |
| Check what was completed | [Execution status](reports/execution_status.md) |

Use the [`diverse-cod` branch](https://github.com/RaziqZaman/CoD/tree/diverse-cod):

```bash
git clone --branch diverse-cod --single-branch https://github.com/RaziqZaman/CoD.git
cd CoD
```

## Studies in this branch

| Study | Executed scope | Saved metric records | Result |
|---|---|---:|---|
| [Initial SST-2](results/primary/analysis/results.md) | Budget 32; five seeds; six main arms and three real-only controls | 43 / 45 | Four-anchor diverse selection was worse than random; eight-anchor means tied over four feasible pairs. |
| [Multiclass boundary study](diverse_cod/BOUNDARY_STUDY_RESULTS.md) | Three datasets; two-seed screen, then three fresh Emotion seeds | 45 / 45 | Emotion's +10.50-point screen became −14.22 points on confirmation. |
| [Six-dataset local reproduction](results/paper_reproduction/analysis/results.md) | **Budget 32 only**; five seeds; six arms | 180 / 180 | CoD exceeded KD on 2/6 datasets with Qwen3B and nominal CFE labels. |
| [Generator robustness](results/generator_suite/analysis/RESULTS.md) | Four generators × six datasets × five seeds × four arms | 472 / 480 | Effects changed with the generator; eight infeasible cells remain missing. |

The **740 saved metric records** include repeated baseline settings across study
roots; they are not 740 independent tests of the hypothesis. Paper GPT-4o results
are external reference results, never local execution evidence. Reproduction
budgets 8/16/64/128/512 were planned but are not completed studies.

## Recompute results without a GPU

```bash
bash scripts/setup_diverse_cod.sh --analysis
.venv-analysis/bin/python -m diverse_cod.analyze \
  --root results/primary --output /tmp/cod-primary-analysis
```

This regenerates tables and figures from committed metrics. The
[reproduction guide](reports/reproducibility.md) covers all suites, integrity
checks, saved-data student replay, and fresh GPU runs with separate outputs.
Reports, CSVs, and PNG/PDF figures are also readable directly on GitHub.

## How the method works

1. Prepare disjoint train/development/evaluation sets; sample nested balanced anchors.
2. Generate CFEs locally; apply surface checks and save teacher diagnostics.
3. Give random and diverse selection the same eligible pool. Diverse selection
   spreads directions of `h_teacher(CFE) − h_teacher(anchor)`.
4. Train DeBERTa-small with hard-label cross entropy plus
   `20 × T² × KL(teacher || student)`, where `T=2`.
5. Report final-checkpoint accuracy, macro-F1, teacher agreement, paired seed
   comparisons, infeasibility, runtime, and memory diagnostics.

**Study definitions matter.** Initial SST-2 and multiclass experiments require a
verified teacher flip. Later reproduction and generator studies use the requested
counterfactual class as the label; teacher agreement is diagnostic. These
protocols must not be pooled. Automatic checks do not establish semantic
correctness, and angular spread does not prove decision-boundary coverage.

## Repository map

| Path | Purpose |
|---|---|
| [`diverse_cod/`](diverse_cod/) | Pipeline, configurations, protocols, and tests |
| [`results/`](results/) | Run metrics, selections, training traces, summaries, and figures |
| [`evidence/`](evidence/) | Portable provenance, diagnostics, and saved student replay inputs |
| [`reports/`](reports/) | Narrative, reproduction guide, status, presentation outline |
| [`docs/`](docs/) | Study index, artifact definitions, extension instructions |
| [`scripts/`](scripts/) | Setup and handoff utilities |
| [`cfx-generator/`](cfx-generator/), [`scripts_cfx/`](scripts_cfx/), [`text-classification/`](text-classification/) | Preserved upstream implementation |

Large weights and full working caches are regenerated by the pipeline. See the
[artifact guide](docs/DATA_AND_ARTIFACTS.md) for exactly what is included.

## Attribution

Based on Faisal Hamman, Pasan Dissanayake, Yanjun Fu, and Sanghamitra Dutta,
*Few-Shot Knowledge Distillation of LLMs With Counterfactual Explanations*,
NeurIPS 2025. The [preserved upstream README](docs/UPSTREAM_README.md) contains
the original authors, citation, and workflow. That workflow has different
dependencies and execution assumptions from this branch's `diverse_cod` pipeline.

## December 7 experiment update

### 1. The claim we tested

**At a fixed student training budget, can selecting counterfactuals that span
different directions in the teacher's representation space compensate for having
fewer independently labeled originals?** The original studies compare diverse
and random selection. The newer studies ask a more specific question: does
globally optimizing directional diversity help more than selecting candidates
close to the teacher's classification boundary, when both selectors receive the
same candidate pool and the same number of examples per original?

The motivation is that several rewrites of one original can be redundant.
Directions of `h_teacher(CFE) − h_teacher(original)` provide a measurable proxy
for different changes. We test whether spreading these directions improves a
student's held-out accuracy; the geometry alone does not establish useful
semantic variation or coverage of the true decision boundary.

**Current finding:** benefits depend on the prompt, teacher checks, dataset, and
comparator. With Phi-3.5-mini, a custom prompt, and required teacher flips, global
diversity has positive paired mean differences versus KD on all five tested
datasets, but only Sentiment140's unadjusted 95% interval excludes zero. Against
the matched boundary selector, the corresponding positive interval is on SST-2.
These are conditional gains, not evidence that diverse CFEs reliably replace
real labels across settings. The earlier failed multiclass confirmation remains
part of the result.

### 2. What we did

The December studies retain a **32-example student budget** and separate three
supervision allocations:

| Condition | Labeled originals | Generated examples | Selection |
|---|---:|---:|---|
| KD | 32 | 0 | Real examples only |
| Local single-output “Paper CoD” | 16 | 16 | One greedy generation per original |
| Global diversity / global boundary | 8 | 24 | Three selected CFEs per original |

Thus global methods use 75% fewer original student labels than KD and 50% fewer
than single-output CoD. This is a **student supervision comparison**, not an
end-to-end annotation or compute saving: the frozen teachers already required
training data, and candidate generation and selection add cost.

The student is DeBERTa-v3-small, distilled from frozen DeBERTa-base teachers.
Completed fits use 10 epochs, batch size 8, learning rate `5e-5`, and
`CE + 20 × T² × KL(teacher || student)` with `T=2`: 40 optimizer steps at budget
32, followed by final-checkpoint evaluation. The extended seeds preserve the
earlier teachers, evaluation sets, training settings, and nested original-example
sampling. See the [saved training config](results/phi30_no_cola_20261207/configs/kd.json)
and [input consistency check](results/phi30_no_cola_20261207/input_postflight.json).

**Global selectors.** Diversity maximizes the minimum cosine distance among all
24 normalized own-original displacement vectors, including pairs from different
originals, subject to exactly three selections per original. Completed solutions
require an optimality certificate for that finite pool. Boundary selection
minimizes the sum of absolute binary teacher-logit margins under the same quotas
and eligibility rules. It chooses candidates nearest the teacher's boundary in
logit space. This is a stronger control for the selection objective than comparing
different prompts or different original-example budgets. The latest grid does
not include a new random-selection arm; the older random/greedy arms used
different pools and remain contextual evidence.

**Prompts and checks.** Each global selector is crossed with a custom
editing-strategy prompt or the repeated paper prompt, and with nominal or strict
teacher eligibility. Generation starts with 16 stochastic attempts per original
and permits up to 80. Deficient originals are retried in both prompt arms so
attempt counts match; Phi nominal and strict selection share the final pools.
Both global prompts use the teacher's predicted source class. Nominal selection
uses requested target labels without requiring a teacher flip. Strict selection
requires a flip and target-class agreement. Shared checks remove invalid,
overlapping, or duplicate candidates, including duplicate text across originals.
Insufficient pools produce an infeasible condition, with no duplicate padding,
replacement originals, or imputation. The [global protocol](diverse_cod/config/global_selection_600.json)
and [selector implementation](diverse_cod/global_select.py) define these rules.

**What “Paper CoD” means here.** The single-output control uses the paper's
Appendix C.2 wording with the original's supplied class, one greedy output, and
the opposite supplied class as the generated label. Raw outputs are retained,
including malformed or unchanged responses; there is no candidate pool,
cleaning, or retry. Its “+ flip” variant trains only if **all 16 outputs** change
the teacher's prediction, without additionally requiring agreement with the
supplied target label. Successful checked/unchecked pairs use identical inputs
and seeds. Both this control and the repeated-paper-prompt global arms use local
models, so neither is an exact replication of the paper's GPT-4o experiment.
Comparing global selection to single-output CoD changes original count, source
labels in prompts, generation, filtering, and selection together. See the
[single-output protocol](diverse_cod/config/paper_single_240.json).

**Study sequence and counts.** A completed cell has a trained student and saved
metrics; an infeasible cell is a recorded outcome without a fitted student.

| Added study | Scope | Completed / planned | Infeasible |
|---|---|---:|---:|
| [December 4 global selection](results/global_selection_20261204/completion.json) | Four generators × six datasets × five seeds × two prompts × two selectors; additional strict-policy arms for Phi | 490 / 600 | 110 |
| [December 4 single-output controls](results/paper_single_20261204/completion.json) | Four generators × six datasets × five seeds × two flip policies | 123 / 240 | 117 |
| [Phi 10-seed aggregate](results/phi10_no_cola_20261204/analysis/audit.json) | Five datasets excluding CoLA; 11 conditions; seeds 0–9 | 403 / 550 | 147 |
| [Phi 30-seed aggregate](results/phi30_no_cola_20261207/analysis/audit.json) | Same five datasets and 11 conditions; seeds 0–29 | 1,255 / 1,650 | 395 |

The last two rows **overlap earlier studies**. The 10-seed extension adds 200
completed and 75 infeasible outcomes on seeds 5–9. The 30-seed extension reuses
all 550 outcomes from seeds 0–9 and adds **852 completed and 248 infeasible**
outcomes on seeds 10–29. It is not a fresh 1,650-fit replication. Across the
original four studies and these additions, there are **2,405 stored student
metric records** (`740 + 490 + 123 + 200 + 852`), excluding three handoff
validation/replay records. Repeated baselines, identical-policy fits, and shared
data do not make these independent tests. See the [30-seed manifest](results/phi30_no_cola_20261207/suite_config.json)
and [per-cell source/status table](results/phi30_no_cola_20261207/analysis/run_metrics.csv).

The four-generator studies use Qwen2.5-1.5B, SmolLM2-1.7B, Qwen2.5-3B, and
Phi-3.5-mini on Amazon, CoLA, IMDb, SST-2, Yelp, and Sentiment140. The 10-/30-seed
extensions use **Phi only and exclude CoLA**; they do not extend the multiclass
studies. Dataset preprocessing still matters: Amazon texts have at most 60
characters, IMDb reviews at most 300, and Yelp reviews at most 250 with ratings
1/2 mapped negative, 4/5 positive, and rating 3 removed. The latest evaluation
sizes are Amazon 113, IMDb 875, SST-2 872, Yelp 8,560, and Sentiment140 359.
These are the implemented filtered benchmarks, not full-dataset performance.
See [data definitions](docs/DATA_AND_ARTIFACTS.md#dataset-definitions).

### 3. What happened

The early negative findings have not disappeared: the initial random/diverse
comparison showed no dependable diversity advantage, and Emotion's +10.50-point
screen became −14.22 points on fresh confirmation seeds. The subsequent
four-generator studies exposed sensitivity to prompt behavior and candidate
availability. In the December single-output study, all 120 unchecked conditions
ran, but only **3 of 120** checked conditions had all 16 outputs flip. In the
global study, Qwen3B's paper-prompt Amazon and CoLA arms were entirely infeasible;
Phi's strict CoLA arms were infeasible under both prompts. Recorded failures
include duplicate outputs, token-limit responses, and teacher nonflips. Sources:
[single-output audit](results/paper_single_20261204/analysis/final_audit.json),
[global failure groups](results/global_selection_20261204/analysis/failure_groups.csv),
and [global paired comparisons](results/global_selection_20261204/analysis/paired_comparisons.csv).

That global screen also contained positive diversity-minus-boundary contrasts:
Qwen1.5B/custom/IMDb was +17.92 points [6.44, 29.40], and SmolLM2/paper/CoLA was
+34.63 [23.01, 46.25]. These are examples from five-pair, unadjusted comparisons
among many tested settings, not a universal diversity effect. The linked paired
CSV retains the full screen, including negative and inconclusive contrasts.

**Latest 30-seed results.** Each cell below is mean accuracy in percent, followed
by **completed seeds / 30**. A dash means no completed fit. “Paper” in a global
row means repeated stochastic paper prompting; “Paper CoD” means the distinct
single-output control described above. “+ flip” means the corresponding strict
global or checked single-output policy. Means use available completed seeds;
different rows can cover different subsets, so use paired contrasts for claims.

| Method | Amazon | IMDb | SST-2 | Yelp | Sentiment140 |
|---|---:|---:|---:|---:|---:|
| KD | 69.38 (30/30) | 85.41 (30/30) | 65.65 (30/30) | 85.39 (30/30) | 56.69 (30/30) |
| Paper CoD | 65.99 (30/30) | 78.35 (30/30) | 61.28 (30/30) | 87.43 (30/30) | 53.96 (30/30) |
| Paper CoD + flip | — (0/30) | 88.34 (1/30) | 52.91 (3/30) | 90.12 (7/30) | — (0/30) |
| Diversity · paper | 64.41 (14/30) | 75.45 (29/30) | 61.02 (13/30) | 82.12 (23/30) | 56.55 (23/30) |
| Diversity · custom | 69.32 (30/30) | 83.36 (30/30) | 62.67 (26/30) | 85.70 (30/30) | 59.81 (30/30) |
| Boundary · paper | 65.68 (14/30) | 73.12 (29/30) | 57.02 (13/30) | 78.98 (23/30) | 56.05 (23/30) |
| Boundary · custom | 67.94 (30/30) | 79.36 (30/30) | 56.70 (26/30) | 81.73 (30/30) | 56.88 (30/30) |
| Diversity · paper + flip | 69.14 (8/30) | 83.35 (25/30) | 67.35 (12/30) | 85.11 (21/30) | 59.02 (18/30) |
| Diversity · custom + flip | 70.94 (30/30) | 86.77 (29/30) | 67.90 (24/30) | 86.82 (29/30) | 63.66 (28/30) |
| Boundary · paper + flip | 69.69 (8/30) | 79.24 (25/30) | 64.86 (12/30) | 80.78 (21/30) | 59.81 (18/30) |
| Boundary · custom + flip | 70.50 (30/30) | 85.35 (29/30) | 62.82 (24/30) | 83.61 (29/30) | 61.70 (28/30) |

Source: [summary CSV, including SDs, intervals, macro-F1, and teacher agreement](results/phi30_no_cola_20261207/analysis/summary.csv).
Also available: [accuracy/coverage figure](results/phi30_no_cola_20261207/analysis/accuracy_ci95.png)
and [paired differences versus KD](results/phi30_no_cola_20261207/analysis/paired_delta_ci95.png).

**Paired evidence for custom-prompt diversity with flips.** Entries are the
method's accuracy minus the comparator's accuracy in **percentage points**, with
a two-sided 95% Student-t interval over shared completed seeds. These are
exploratory intervals without multiple-comparison correction. Here the three
contrasts share the same `n` within each dataset.

| Dataset | Paired n | Versus KD | Versus Paper CoD | Versus Boundary · custom + flip |
|---|---:|---|---|---|
| Amazon | 30 | +1.56 [−3.60, 6.73] | +4.96 [−0.04, 9.95] | +0.44 [−2.08, 2.96] |
| IMDb | 29 | +1.39 [−0.14, 2.91] | +8.76 [3.71, 13.81] | +1.42 [−0.68, 3.51] |
| SST-2 | 24 | +1.87 [−2.69, 6.43] | +7.85 [1.78, 13.91] | +5.08 [1.61, 8.55] |
| Yelp | 29 | +1.39 [−1.91, 4.68] | −0.46 [−2.45, 1.52] | +3.21 [−0.21, 6.62] |
| Sentiment140 | 28 | +7.11 [1.94, 12.29] | +9.42 [3.73, 15.11] | +1.96 [−0.96, 4.88] |

KD and Paper CoD contrasts are in the [saved paired CSV](results/phi30_no_cola_20261207/analysis/paired_comparisons.csv).
The boundary contrasts above were calculated from the combined 30-seed
[per-run CSV](results/phi30_no_cola_20261207/analysis/run_metrics.csv) using the
same interval convention; they are not rows in that saved paired CSV. The
recalculation below includes all three comparators.

Other selector comparisons also matter. With the custom prompt and nominal
labels, diversity minus boundary is positive on all five dataset means; its
unadjusted intervals exclude zero on SST-2 (+5.97 [1.43, 10.51], 26 pairs) and
Yelp (+3.98 [0.23, 7.73], 30 pairs). With the paper prompt and strict eligibility,
diversity's mean is below boundary on Amazon and Sentiment140 and above it on the
other three datasets. Thus a positive result in the highlighted configuration
does not establish that diversity always beats boundary selection.

### 4. What we conclude

**The broad claim that directional diversity reliably substitutes for independent
labels is not established.** The original multiclass result failed confirmation,
and later performance depends strongly on how candidates are generated and
checked. More seeds provide a clearer conditional result rather than erasing
those failures.

The latest custom-prompt/strict method is promising: it trains with eight labeled
originals, has higher matched mean accuracy than 32-original KD on all five
datasets, and improves on the single-output CoD control on IMDb, SST-2, and
Sentiment140 with unadjusted intervals above zero. However, its KD advantage has
an interval above zero only on Sentiment140. The cleaner selector-only comparison
supports a gain over boundary selection on SST-2 under this configuration. The
evidence supports testing this specific protocol further, not claiming a
generator-independent improvement or equivalence to KD on the remaining tasks.

A natural next study would freeze the protocol in advance, include a random
selector using the same new pools, evaluate additional generators and the omitted
datasets/budgets, and include human checks of counterfactual validity. Those are
proposed follow-ups, not completed work.

### 5. What did not work, and what remains uncertain

- **Generating usable flips is a bottleneck.** The latest single-output checked
  control completes only 11/150 conditions, including zero on Amazon and
  Sentiment140. Its high Yelp mean comes from just seven feasible seeds. Custom
  strict global selection completes 140/150 per selector, versus 84/150 for
  strict paper prompting, but requires a candidate pool and repeated generation.
  Better feasibility is itself useful evidence; the methods do not have equal
  generation cost.
- **Missingness can favor easier cases.** The 395 infeasible outcomes are not
  zero-accuracy models and are not silently dropped from coverage reporting.
  Paired contrasts condition on feasibility; they do not measure performance on
  the original full seed population. A completed study means every planned cell
  has an outcome, not that every condition trained successfully.
- **These are exploratory comparisons.** Many methods, prompts, policies, and
  datasets were examined, with no multiplicity correction. The 30-seed aggregate
  includes the earlier seeds; it is not an independent confirmation sample.
  Its intervals describe variation across available seeds under fixed evaluation
  sets and teachers, not uncertainty over new datasets or generator families.
  An interval containing zero establishes neither equivalence nor no effect.
- **Coverage is limited.** The final extension uses one generator, five binary
  datasets, budget 32, short-text filters, and a small Amazon evaluation set.
  CoLA is excluded from the extension; the earlier CoLA failures remain in the
  record. The final extension does not establish performance on CoLA, the
  multiclass tasks, other budgets, or the original paper's GPT-4o setting.
- **Teacher checks and geometry are proxies.** A teacher flip need not be a
  semantically faithful counterfactual, especially if the teacher was wrong on
  the original. A finite-pool optimum certifies the stated angular objective,
  not semantic diversity, decision-boundary coverage, or student accuracy.
  Automatic diagnostics are not a completed human validity study. Macro-F1 and
  teacher agreement remain available alongside accuracy for checking collapse.
- **Artifact portability is incomplete for the newer runs.** The committed
  audits record successful producer-side verification, but the original
  740-record replay package has not been extended to all newer results. Do not
  treat the older handoff's full replay claims as covering the 30-seed suite.

### Evidence and reproduction for the added studies

The latest [saved audit](results/phi30_no_cola_20261207/analysis/audit.json)
records 1,255 completed prediction checks, 395 terminal infeasibility checks, and
no errors; there are no pending or uncertified outcomes. That is a saved audit
result, separate from retraining and from what a fresh checkout can verify.

The committed per-run metrics, selections, training traces, failures, CSVs,
figures, source snapshots, and configs allow inspection of the reported outcomes.
In these files, `train.jsonl` is an optimization trace, not the student input
dataset. The newer prediction archives (`predictions.npz`) and working
`artifacts/` caches are ignored by Git. Full prediction verification, replay, or
rerunning global optimization therefore requires those original files or their
regeneration; the saved certificates do not mean an auditor reran the optimizer.

**Recalculate the paired table from the committed CSV without a GPU.** This
checks the aggregation of reported accuracies; it does not independently
recompute them from predictions. Run from the repository root after the analysis
environment setup shown earlier:

```bash
.venv-analysis/bin/python - <<'PY'
import csv
from math import sqrt
from statistics import mean, stdev
from scipy.stats import t

path = 'results/phi30_no_cola_20261207/analysis/run_metrics.csv'
with open(path) as stream:
    rows = [r for r in csv.DictReader(stream) if r['status'] == 'completed']
for dataset in ('amazon', 'imdb', 'sst2', 'yelp', 'sentiment140'):
    def scores(method):
        return {int(r['seed']): float(r['accuracy_percent']) for r in rows
                if r['dataset'] == dataset and r['method'] == method}
    selected = scores('diversity_custom_flip')
    for baseline in ('kd', 'paper_cod', 'boundary_custom_flip'):
        reference = scores(baseline)
        seeds = sorted(selected.keys() & reference.keys())
        differences = [selected[s] - reference[s] for s in seeds]
        n = len(differences)
        if n < 2:
            print(dataset, baseline, f'n={n}; interval unavailable')
            continue
        delta = mean(differences)
        half = t.ppf(.975, n - 1) * stdev(differences) / sqrt(n)
        print(dataset, baseline, f'n={n}: {delta:+.2f} '
              f'[{delta - half:.2f}, {delta + half:.2f}] pp')
PY
```

With the original evaluation/candidate caches and prediction archives present,
the full report/audit can be regenerated into a separate directory:

```bash
.venv-analysis/bin/python scripts/report_phi30_suite.py \
  --root results/phi30_no_cola_20261207 --output /tmp/cod-phi30-analysis
```

That command is **not a clean-checkout-only audit**: the reporter reads historical
and extension files under `artifacts/` as well as per-run predictions. The
[30-seed runner](scripts/run_phi30_suite.py) and [10-seed runner](scripts/run_phi10_suite.py)
preserve the actual extension workflow but use fixed historical/output paths;
they are not generic fresh-run recipes. The [30-seed execution log](results/phi30_no_cola_20261207/execution.json)
records about 5.7 hours for the added stages on the original machine, mostly in
the global stage; this excludes earlier studies and is not a clean-machine cost
estimate. The older [research report](reports/research_report.md),
[experiment guide](docs/EXPERIMENTS.md), [results catalog](results/handoff/headline_results.md),
and [execution status](reports/execution_status.md) still describe the original
handoff; use the linked December artifacts and this update for the newer work.
