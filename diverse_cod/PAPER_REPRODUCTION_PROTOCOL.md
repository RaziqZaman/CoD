# CoD paper reproduction protocol

This study targets Table 1 (KD and KD+CoD rows) of Hamman et al., *Few-Shot
Knowledge Distillation of LLMs With Counterfactual Explanations* (NeurIPS 2025).
It covers all six datasets, budgets 8/16/32/64/128/512, and seeds 0--4. KD uses
`k` real examples; CoD uses `k/2` real anchors and one CFE per anchor.

## Fixed implementation

- Teacher sampling follows the released trainer: shuffle with seed 0 and cap
  training sets larger than 5,000 examples at 5,000. Each teacher manifest
  records the source count, selected count, cap, and shuffle seed.

- Teacher: DeBERTa-v3-base, eight epochs, effective batch 32, Adam parameters
  reported in the appendix. SST-2 uses the pinned compatible public checkpoint.
- Student: DeBERTa-v3-small, ten epochs, batch 8, learning rate 5e-5, KD weight
  20, temperature 2, and the released CE plus teacher-to-student KL direction.
- Data: balanced nested subsets ensure every smaller budget is a prefix of the
  corresponding larger-budget subset for a seed. Evaluation uses labeled public
  validation/test data and is never consulted for teacher selection or CFE retry.
- CFE validation: generated text must pass surface QC and flip the frozen teacher
  to the requested target. KD and CoD retain the same total training budget.

## Known non-exact component

- The paper uses the requested counterfactual class as the CFE label and does
  not require its teacher to verify the flip. The main reproduction follows
  that nominal-label policy while retaining teacher predictions and agreement
  as diagnostics. A stricter teacher-verified generation attempt is preserved
  separately; it left 35/256 Amazon seed-0 anchors infeasible after 40 attempts.

The authors did not release their generated CFE data and the required
`gpt-4o-2024-11-20` credential is unavailable. This study therefore substitutes
the pinned local `Qwen/Qwen2.5-3B-Instruct` generator. It is a reproduction of the
training/data claim under a documented generator substitution, not an exact
regeneration of Table 1. The released scripts also conflict with the paper
(xsmall/100 epochs in `run_seed.sh` versus small/10 epochs in Table 1 and the
appendix); the peer-reviewed paper specification takes precedence.

## Evaluation

Every attempted cell is reported. For each dataset/method/budget, report the
five-seed mean and sample standard deviation, the difference from the published
mean, and whether the published mean lies inside our t interval. CoD versus KD is
paired by seed. No dataset, budget, or seed is excluded based on its result.
