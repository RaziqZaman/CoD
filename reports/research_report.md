# Diverse-CoD research report

## Question and method

The experiment asked whether multiple directionally diverse CFEs can replace
independent real labels under a fixed 32-example student budget. The main
comparisons used 32 originals; 16 originals plus one CFE each; 8 originals plus
three random or diverse CFEs each; and 4 originals plus seven random or diverse
CFEs each. Real-only 16/8/4 controls were also run. Anchors were balanced,
nested, and paired by seed. Random and diverse selection shared eligible pools.

The diversity vector was the normalized difference between a candidate and its
anchor in the teacher's final hidden layer, pooled by masked mean while excluding
special and padding tokens. A deterministic greedy max-min algorithm selected
directions with maximum minimum cosine distance.

## Results

| Condition | Real / total | Completed seeds | Accuracy mean ± SD |
|---|---:|---:|---:|
| Standard CoD | 16 / 32 | 5 | 70.55 ± 10.12% |
| KD | 32 / 32 | 5 | 65.67 ± 6.19% |
| Random, 3/anchor | 8 / 32 | 4 | 64.71 ± 11.31% |
| Diverse, 3/anchor | 8 / 32 | 4 | 64.71 ± 11.90% |
| Random, 7/anchor | 4 / 32 | 5 | 60.87 ± 7.69% |
| Diverse, 7/anchor | 4 / 32 | 5 | 58.12 ± 6.22% |
| Real only | 16 / 16 | 5 | 62.82 ± 7.70% |
| Real only | 8 / 8 | 5 | 59.29 ± 3.57% |
| Real only | 4 / 4 | 5 | 56.58 ± 3.89% |

Standard CoD exceeded KD by 4.89 percentage points on average, but the exploratory
paired 95% t interval [-18.23, 8.46] was wide. The local generator therefore
reproduced the qualitative CoD advantage in the point estimate, not an exact
paper number or a conclusive effect.

At four anchors, diverse selection underperformed the exact-pool random control
by 2.75 points; its paired exploratory interval was [-5.13, -0.38]. At eight
anchors the four feasible pairs had an average difference of 0.00 points; no
interval was reported because the predeclared minimum was five pairs. Seed 2 was
infeasible for both methods because one anchor produced only two valid CFEs after
320 attempts. This failure is scientifically relevant evidence about the local
generator and was not repaired with duplicates.

Across the initial 32 attempts per anchor, validity rates ranged from 58.98% to
66.02% for ordinary seeds; targeted retries lowered aggregate rates for difficult
seeds. Generation consumed 515.5 measured GPU-seconds (0.143 GPU-hours), peaked
at 3.32 GB reserved VRAM, and produced cached candidate/audit files. The 43
completed student runs consumed 141.0 measured training seconds plus 8.3 seconds
of evaluation and peaked at 2.72 GB allocated VRAM.

## Interpretation

The primary data do not support the hypothesis that angularly diverse CFEs add
label efficiency beyond more CFEs from the same pool. Diversity reliably changed
the geometric selection statistic, but did not improve held-out accuracy. At the
tested points, 16 real anchors in standard CoD were the smallest observed budget
that reached the standard-CoD target; sparse points do not permit a precise
equivalent-label estimate.

Likely explanations include noisy local CFEs, very short phrase anchors,
representation-space diversity that does not correspond to useful semantic
boundary coverage, and optimization variance in the extreme few-shot regime.
The result does not establish equivalence at eight anchors, nor does it prove
that diversity cannot help with a stronger generator or human quality control.

All detailed metrics, paired data, and figures are under `results/primary/analysis/`.
IMDB and k=16/k=64 are implemented but remain pending; the primary negative result
and generator infeasibility were prioritized for a complete, honest SST-2 study.
