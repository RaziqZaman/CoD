# 12-minute presentation plan

Use [slide-ready Markdown](../presentation/slides.md) as the starting deck.
The [research report](research_report.md) gives the full narrative; the
[generated headline report](../results/handoff/headline_results.md) and
[statistics JSON](../results/handoff/headline_statistics.json) provide exact numbers.

## Slide sequence

| Slide | Time | Main point | Evidence or visual |
|---|---:|---|---|
| 1. Question | 1 min | Can diverse CFEs replace real labels in few-shot distillation? | Define KD, CoD, CFE; credit the original paper |
| 2. Controlled comparison | 1 min | Fixed total budget 32, matched anchors/pools, random vs diverse | Allocation table in [experiment guide](../docs/EXPERIMENTS.md) |
| 3. Method and protocol differences | 1.5 min | Max-min teacher-direction selection; verified vs nominal CFE labels | Method diagram/text in the slide source; label-policy table |
| 4. Initial SST-2 | 1.5 min | CoD's mean rises, but diversity does not improve label efficiency | [Accuracy plot](../results/primary/analysis/figures/sst2_k32_accuracy_vs_anchors.png) |
| 5. Fresh-seed confirmation | 1 min | Emotion's +10.50-point screen becomes −14.22 on confirmation | Three-row seed table from [boundary report](../diverse_cod/BOUNDARY_STUDY_RESULTS.md) |
| 6. Six-dataset local reproduction | 1.5 min | Local Qwen CoD exceeds KD on only 2/6 datasets at k=32 | Six dataset contrasts in [headline report](../results/handoff/headline_results.md) |
| 7. Generator robustness | 1.5 min | Both CoD and diversity effects change with generator family | [Cross-generator plot](../results/handoff/figures/generator_contrasts.png) |
| 8. Quality and failure modes | 1 min | Automatic quality is unequal; teacher flips can be expansive rewrites | [Actual CFE audit](../evidence/audits/validated/sst2/seed0/qualitative_audit.csv) |
| 9. What the evidence supports | 1 min | No general diversity benefit; favorable screens need confirmation | Limitations and corrected significance statements |
| 10. Reproducibility and next step | 1 min | Saved evidence supports analysis and student replay; propose a new controlled intervention | [Validation](validation.md), [extension guide](../docs/EXTENDING.md) |

## Claims and source rows

| Presentation claim | Exact source and selection |
|---|---|
| Primary CoD 70.55% vs KD 65.67% | [primary summary.csv](../results/primary/analysis/summary.csv), dataset `sst2`, conditions `cod` / `kd` |
| CoD−KD +4.89 pp, interval [−8.46,+18.23] | [headline_statistics.json](../results/handoff/headline_statistics.json); or reverse the `kd − cod` row in [primary paired_comparisons.csv](../results/primary/analysis/paired_comparisons.csv) |
| Four-anchor diversity −2.75 pp | Same paired CSV, `diverse_4` vs `random_4`; five seed pairs |
| Eight-anchor tie, four feasible pairs | Same paired CSV, `diverse_8` vs `random_8`; exclude no extra seeds |
| Emotion confirmation −14.22 pp | [boundary runs.csv](../results/boundary_study/analysis/runs.csv), dataset `emotion`, seeds 2/3/4, `diverse_4 − random_4`; bootstrap in headline JSON |
| Six-dataset CoD positive on Amazon/CoLA only | [paper paired CSV](../results/paper_reproduction/analysis/paired_comparisons.csv), reverse `kd − cod` per dataset |
| Generator-specific CoD/diversity effects | [downstream.csv](../results/generator_suite/analysis/downstream.csv), `cod_minus_kd` / `diverse_minus_random`, average the six dataset contrasts |
| Qwen1.5B four wins, one tie, one loss | Same CSV, `qwen25_15b/cod_minus_kd`; SST-2 ties, Yelp loses |
| No generator pair automatically quality-matched | [generator_comparability.csv](../results/handoff/generator_comparability.csv): 0/36 pair/dataset checks pass all bands |
| Qwen3B diversity p=.03125 raw, .125 Holm-adjusted | [headline statistics](../results/handoff/headline_statistics.json): four-generator family of exploratory Wilcoxon tests |
| 740 completed metric records, 10 infeasible declared cells | [experiment_index.json](../results/handoff/experiment_index.json); count records, not independent hypotheses |

## Figure captions and exports

- **Initial SST-2 accuracy versus anchors:** final-checkpoint mean accuracy.
  Error bars are exploratory seed-level 95% t intervals where available.
  The eight-anchor methods have four feasible seeds; real-only controls have
  smaller training budgets. [PNG](../results/primary/analysis/figures/sst2_k32_accuracy_vs_anchors.png)
  · [PDF](../results/primary/analysis/figures/sst2_k32_accuracy_vs_anchors.pdf).
- **Diverse minus random at matched anchors:** primary SST-2 paired mean
  differences; negative values favor random. The four-pair eight-anchor result
  has no five-pair interval. [PNG](../results/primary/analysis/figures/sst2_k32_random_vs_diverse.png)
  · [PDF](../results/primary/analysis/figures/sst2_k32_random_vs_diverse.pdf).
- **Generator contrasts:** means across six dataset-level paired contrasts,
  with each dataset weighted equally. The plot summarizes nominal-label
  studies and must not be merged with the teacher-verified primary experiment.
  [PNG](../results/handoff/figures/generator_contrasts.png)
  · [PDF](../results/handoff/figures/generator_contrasts.pdf).

Use PDF for vector graphics or PNG for direct slide insertion. The
[reproduction guide](reproducibility.md) gives commands to regenerate these
assets. All figures have machine-readable source tables; avoid copying a plot
without its seed counts, protocol, and metric units.

## Speaker cautions

Distinguish accuracy (%) from differences (percentage points), SD from intervals,
and screening from confirmation. Do not claim exact paper reproduction, equal
generator quality, universal failure of diversity, or a refutation of GPT-4o.
None of the four generator Wilcoxon comparisons meets .05 after Holm correction.
The original external teacher has limited provenance; human semantic validation
remains unperformed.
