# 12-minute presentation outline

1. **Motivation (1 min):** Few-shot KD is label-limited; CoD uses one local
   counterfactual per anchor to probe a teacher boundary.
2. **Question (1 min):** Can several directionally different CFEs compensate for
   reducing real anchors from 16 to 8 or 4 under a fixed total budget of 32?
3. **Design (1.5 min):** Six fixed-budget conditions, three real-only controls,
   five balanced nested seeds, shared random/diverse pools, untouched evaluation.
4. **Local pipeline (1.5 min):** DeBERTa teacher/student, 4-bit Qwen generator,
   teacher flip validation, deduplication, cached logits and resumable runs.
5. **Diversity algorithm (1 min):** Final-layer masked-mean deltas, unit vectors,
   deterministic greedy max-min angular separation. Emphasize proxy status.
6. **CoD reproduction result (1 min):** Standard CoD 70.55% versus KD 65.67%;
   local method reproduction with wide uncertainty, not exact paper replication.
7. **Diversity result (1.5 min):** Four anchors: diverse 58.12%, random 60.87%,
   paired -2.75 pp. Eight anchors: both 64.71% over four feasible pairs.
8. **Failure and audit (1 min):** Seed 2 infeasible after 320 attempts; no padding.
   Show qualitative long rewrites from short SST-2 phrases.
9. **Interpretation (1 min):** Angular diversity rose but accuracy did not. More
   geometric spread is not guaranteed semantic coverage or useful supervision.
10. **Limits and next experiment (1.5 min):** Human CFE audit, distance-matched
    control, stronger generator, then pending IMDB/k=16/k=64 if warranted.
