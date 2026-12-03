# Generator suite: ten-seed analysis and CFE quality

This folder extends the generator robustness suite from five to ten seeds and
analyses the counterfactual examples (CFEs) the open generators produce. It does
not change any existing pipeline code, configuration or published result.

## What was run

Seeds 5-9 were run with the unchanged configs
`diverse_cod/config/generator_suite_{phi35,qwen15,qwen3,smollm}.json`
(k = 32; conditions kd, cod, random_8, diverse_8), using
[scripts/run_generator_suite_extra_seeds.ps1](../scripts/run_generator_suite_extra_seeds.ps1)
on a Windows machine with an RTX 4060 Ti. Seeds 0-4 are the committed results in
`results/generator_suite`.

Their `metrics.json` and `run.json` files are in
[data/generator_suite_seeds5-9](data/generator_suite_seeds5-9). They are kept out of
`results/` on purpose, so the evidence manifest checked by `scripts/verify_handoff.py`
is unchanged. Phi-3.5-mini has 9 infeasible cells in seeds 5-9 (too few eligible
candidates for an anchor), as it had 6 in seeds 0-4.

Known differences from the seeds 0-4 setup:

- The SST-2 teacher is the same downloaded checkpoint. The other five teachers were
  retrained locally with `diverse_cod/train_teacher.py` and the same config; their test
  accuracy differs from the committed teachers by 0-2 points.
- As in the committed suite, `require_teacher_flip` is false: CFEs are trained with the
  requested label whatever the teacher predicts, and `cod` picks one CFE per anchor at
  random from up to 32 sampled candidates (temperature 0.9). The paper instead queries
  GPT-4o once per sentence at temperature 0.

## Scripts

Run from the repository root with the project environment.

| Script | What it does | Output |
|---|---|---|
| [cod_vs_kd_10seeds.py](cod_vs_kd_10seeds.py) | Paired-by-seed difference between two conditions (default CoD - KD), 10000-sample bootstrap 95% CI per cell and per generator | `output/<A>_vs_<B>_10seeds/` |
| [condition_table.py](condition_table.py) | Mean accuracy of kd, cod, random_8 and diverse_8 per generator, with the paired difference to KD | [output/condition_table_10seeds.csv](output/condition_table_10seeds.csv) |
| [export_replay_seeds.py](export_replay_seeds.py) | Writes the exact training inputs of seeds 5-9 in the `evidence/replay` format (needs the local `runs/` and `artifacts/` folders) | [output/replay_seeds5-9](output/replay_seeds5-9) |
| [cfe_quality.py](cfe_quality.py) | Per CFE: teacher flip, teacher probability and logit margin of the training label, normalized edit distance; run-level correlations with CoD - KD | [output/cfe_quality_seeds0-9](output/cfe_quality_seeds0-9) |
| [cfe_quality_figures.py](cfe_quality_figures.py) | Figures for the quality analysis | `output/cfe_quality_seeds0-9/figures/` |
| [cfe_diversity.py](cfe_diversity.py) | Distinct rewrite texts per anchor, rejection reasons, and the logged angle between selected CFE directions (random_8 vs diverse_8) | [output/cfe_diversity_seeds0-9](output/cfe_diversity_seeds0-9) |
| [cfe_margin.py](cfe_margin.py) | Distance of CFEs and real sentences from the teacher boundary, measured with the logit margin d | [output/cfe_margin_seeds0-9](output/cfe_margin_seeds0-9) |
| [selection_global_vs_greedy.py](selection_global_vs_greedy.py) | For every diverse_8 anchor of seeds 5-9: angles and flipped share of the greedy selection vs the exhaustive global max-min and max-mean triples and the random expectation (no training) | [output/selection_global_vs_greedy_seeds5-9](output/selection_global_vs_greedy_seeds5-9) |
| [flip_only_compare.py](flip_only_compare.py) | Flip-only oracle vs the original selection and vs KD, paired by seed, on the runs where all conditions are feasible | [output/flip_only_seeds5-9](output/flip_only_seeds5-9) |

Commands used:

```bash
python analysis/cod_vs_kd_10seeds.py
python analysis/cod_vs_kd_10seeds.py --a diverse_8 --b random_8
python analysis/cod_vs_kd_10seeds.py --a random_8 --b kd
python analysis/cod_vs_kd_10seeds.py --a diverse_8 --b kd
python analysis/cod_vs_kd_10seeds.py --a diverse_8 --b cod
python analysis/condition_table.py
python analysis/cfe_quality.py \
    --replay-root evidence/replay/generator_suite analysis/output/replay_seeds5-9/generator_suite \
    --results-root results/generator_suite analysis/data/generator_suite_seeds5-9 \
    --output analysis/output/cfe_quality_seeds0-9
python analysis/cfe_quality_figures.py --input analysis/output/cfe_quality_seeds0-9
python analysis/cfe_diversity.py
python analysis/cfe_margin.py
python analysis/selection_global_vs_greedy.py
python -m diverse_cod.run_experiments --config analysis/configs/flip_only_phi35.json --stage train
python analysis/flip_only_compare.py
```

`cfe_diversity.py` and `selection_global_vs_greedy.py` read seeds 5-9 candidates from
the local `artifacts/` cache, which is too large to commit; their outputs are included.

### Flip-only oracle (Phi-3.5-mini, seeds 5-9)

[configs/flip_only_phi35.json](configs/flip_only_phi35.json) reruns only the student
training of cod, random_8 and diverse_8 with one change, `require_teacher_flip: true`:
only candidates the teacher classifies as the requested label are eligible, and they
are trained with that label. The cached generations, the selection methods and the
budget of 32 are unchanged. It is an oracle because the teacher filters the CFEs. The
`metrics.json`, `run.json` and `status.json` files are in
[data/flip_only_seeds5-9](data/flip_only_seeds5-9).

22 of 27 runs per condition are feasible; CoLA never is (some anchor always has no
flipped candidate). The other generators have too few flipped candidates for most runs
and were not run.

## Main results (10 seeds, k = 32)

Accuracy in %, mean over 6 datasets; in brackets the paired difference to KD. KD does
not use CFEs, so it is the same for every generator.

| Generator | KD | CoD | random_8 | diverse_8 | CFEs flipped |
|---|---|---|---|---|---|
| Phi-3.5-mini | 73.2 | 73.3 (+0.4) | 74.9 (+1.6) | 70.9 (-2.5) | 85% |
| Qwen2.5-1.5B | 73.2 | 70.6 (-2.7) | 67.5 (-5.8) | 68.6 (-4.7) | 64% |
| Qwen2.5-3B | 73.2 | 60.6 (-12.7) | 56.6 (-16.6) | 59.9 (-13.4) | 43% |
| SmolLM2-1.7B | 73.2 | 70.0 (-3.2) | 63.8 (-9.4) | 67.2 (-6.1) | 28% |

1. CoD does not beat KD with any of the four open generators (the paper reports +4.7
   with GPT-4o). Only Phi on Amazon is clearly above KD; five generator x dataset cells
   are clearly below.
2. Many CFEs are not flipped in the teacher's eyes. Fewer flipped CFEs goes with a larger
   loss to KD across runs (Spearman -0.21), but not within a generator and dataset (-0.02).
3. CFEs are not close to the teacher's decision boundary: only about 5% have |d| < 1,
   against 3% of real sentences, and the median |d| is 4.4-4.5 against 4.8. Closeness to
   the boundary does not predict CoD - KD within a generator and dataset (Spearman 0.02).
4. diverse_8 - random_8: +3.4 (SmolLM), +3.3 (Qwen2.5-3B), +1.1 (Qwen2.5-1.5B, CI
   crosses 0), -4.1 (Phi). The gain follows how diverse the generator's change directions
   are (mean angle 24 degrees for Phi, 43-62 for the others). diverse_8 stays below KD and
   CoD for every generator.

5. A global max-diversity selection widens the mean angle over greedy by only 2-5
   degrees, and diverse selection picks more unflipped CFEs than random (flipped share
   47% vs 65% for Qwen2.5-1.5B, 31% vs 42% for Qwen2.5-3B, 21% vs 31% for SmolLM).
6. Flip-only oracle, Phi-3.5-mini, 19 runs where all conditions are feasible
   (accuracy, difference to KD):

   | Selection | KD | CoD | random_8 | diverse_8 |
   |---|---|---|---|---|
   | Original (all CFEs) | 73.9 | 76.0 (+2.1) | 75.6 (+1.6) | 73.0 (-0.9) |
   | Only flipped CFEs | 73.9 | 81.5 (+7.6) | 76.5 (+2.6) | 76.1 (+2.2) |

   Flip-only minus original: CoD +5.5 (CI [2.0, 9.2]), random_8 +0.9, diverse_8 +3.1
   (CIs cross 0). With flipped CFEs only, random_8 and diverse_8 are about 5 points below
   CoD (CIs exclude 0): at the same budget, 16 anchors with 1 CFE beat 8 with 3.

All relations are correlational; four generators are too few to establish the angle-gain
link, and the oracle covers one generator and five seeds.
