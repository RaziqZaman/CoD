# Does directional diversity make counterfactual distillation more label-efficient?

**Project extension of CoD · 12-minute presentation**

Question: can several different counterfactual directions replace independent
real labels under a fixed student training budget?

Based on Hamman et al., *Few-Shot Knowledge Distillation of LLMs With
Counterfactual Explanations* (NeurIPS 2025).
[Original citation](../docs/UPSTREAM_README.md#citation).

Speaker note: distinguish the paper's contribution from this branch's experiments.
Add group-member names and course information before presenting.

---

## 2. Hold the total budget fixed

| Method | Original labels | Generated CFEs | Total |
|---|---:|---:|---:|
| KD | 32 | 0 | 32 |
| CoD | 16 | 16 | 32 |
| Random-8 / Diverse-8 | 8 | 24 | 32 |
| Random-4 / Diverse-4 | 4 | 28 | 32 |

Random and diverse selection share the same anchors and eligible candidate pool.
Real-only 16/8/4 controls in the initial study have smaller total budgets.

Source: [condition definitions and study scope](../docs/EXPERIMENTS.md).

---

## 3. Change selection, then test generalization

Original anchor → generate CFEs → surface/teacher checks → random or diverse
selection → student distillation → untouched evaluation.

Diverse selection spreads normalized directions
`h_teacher(CFE) − h_teacher(anchor)` using greedy max-min cosine distance.

| Protocol | Eligible labels |
|---|---|
| Initial SST-2 and multiclass | Teacher-verified flips |
| Six-dataset reproduction and generator suite | Requested class; teacher agreement diagnostic |

The student loss is cross entropy + `20 × T² × KL(teacher || student)`, `T=2`.
Angular spread is a proxy, not proof of useful semantic coverage.

Source: [method and limits](../reports/research_report.md).

---

## 4. Initial SST-2: diversity did not improve label efficiency

![Initial SST-2 accuracy versus real anchors](../results/primary/analysis/figures/sst2_k32_accuracy_vs_anchors.png)

CoD: **70.55%**, KD: **65.67%**; paired CoD−KD **+4.89 pp**
with exploratory 95% interval **[−8.46,+18.23]**.

Four-anchor diverse−random: **−2.75 pp**. Eight-anchor means tied over four
feasible pairs; one seed was infeasible for both arms.

Caption: final-checkpoint means; seed-level intervals where available. Real-only
controls have smaller budgets. Sources:
[summary CSV](../results/primary/analysis/summary.csv),
[paired CSV](../results/primary/analysis/paired_comparisons.csv).

---

## 5. A promising screen failed on fresh seeds

Emotion's four-anchor screen: **+10.50 pp** diverse−random on seeds 0–1.

| Fresh seed | Diverse−random accuracy |
|---|---:|
| 2 | −17.35 pp |
| 3 | −0.15 pp |
| 4 | −25.15 pp |
| Mean | **−14.22 pp** |

The five-seed pooled effect is −4.33 pp. The declared success rule failed.

Speaker note: AG News and TREC did not advance. Screening gain alone would have
given the wrong story. Three-seed bootstrap intervals are discrete and unstable.

Sources: [screening decision](../diverse_cod/BOUNDARY_STUDY_SCREEN_DECISION.md),
[confirmation report](../diverse_cod/BOUNDARY_STUDY_RESULTS.md).

---

## 6. Local-generator reproduction: the benefit is inconsistent

At budget 32, Qwen2.5-3B and nominal requested CFE labels:

| Dataset | CoD−KD |
|---|---:|
| Amazon | +0.53 pp |
| CoLA | +1.42 pp |
| IMDB | −5.51 pp |
| SST-2 | −16.54 pp |
| Yelp | −22.89 pp |
| Sentiment140 | −4.07 pp |

Five paired seeds per dataset. This study's label/pool protocol differs from
the initial SST-2 study. Other planned budgets were not completed.

Source: [recomputed six-dataset table](../results/handoff/headline_results.md).

---

## 7. Generator substitution changes both effects

![CoD and diversity effects by generator](../results/handoff/figures/generator_contrasts.png)

CoD−KD means: **+0.20, −2.77, −9.90, +0.65 pp**.

Diverse−random means: **−4.73, +2.77, +2.85, −5.37 pp**.

Order: Qwen1.5B, SmolLM2, Qwen3B, Phi3.5. Each dataset receives equal weight.
Qwen1.5B CoD has four positive dataset means, one tie, one negative.

Speaker note: Qwen3B diversity's raw Wilcoxon p=.03125 becomes .125 after Holm
correction across four generators; none passes corrected .05.

Sources: [downstream CSV](../results/generator_suite/analysis/downstream.csv),
[statistics and uncertainty](../results/handoff/headline_results.md).

---

## 8. A teacher flip can still be an expansive rewrite

Saved anchor: **“lying”**.

One accepted CFE begins **“unbelievably exciting and heartwarming journey…”**
and continues with new claims about the cast and viewing experience.
The teacher changes from negative to positive, but this is not a demonstrated
minimal semantic edit.

Across generators, **0/36** automatic pair/dataset checks pass all stated
quality-comparability bands. Equal downstream settings do not make generated
examples equally good.

Sources: [actual seed-0 CFE audit](../evidence/audits/validated/sst2/seed0/qualitative_audit.csv),
[quality comparisons](../results/handoff/generator_comparability.csv).

Speaker note: this example illustrates a failure mode; it is not an estimated
frequency from a blinded human audit.

---

## 9. What the evidence supports

- Directional diversity does not reliably replace independent real labels.
- A favorable exploratory screen needs fresh-seed confirmation.
- CoD and diversity effects depend on the generator and eligibility policy.
- The studies do not refute the original GPT-4o experiment or all possible
  diversity strategies.

Limits: few seeds, fixed evaluation sets, majority-class collapse in some arms,
unmatched CFE quality, and no human semantic audit.

Source: [full research report](../reports/research_report.md).

---

## 10. A reproducible starting point for the next experiment

The branch includes **740 saved metric records**, with per-run configs, selections,
figures, provenance, and saved student replay inputs.

CPU: recompute tables, quality diagnostics, and metrics from saved predictions.
GPU: replay a student from saved examples and frozen teacher targets.
Full pipeline: regenerate data, teachers, CFEs, and new experiments.

Next intervention: preregister a quality-matched or target-class balanced
selection comparison, then test new seeds.

[Validation record](../reports/validation.md) ·
[Reproduction commands](../reports/reproducibility.md) ·
[Worked extension](../docs/EXTENDING.md)

Speaker note: these record counts are not independent hypothesis-test counts.
Only the documented validation runs were newly trained; the full suite was not
repeated for the handoff.
