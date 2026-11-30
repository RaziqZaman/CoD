# Diverse-CoD: project handoff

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
