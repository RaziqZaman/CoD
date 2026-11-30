# Execution status

This page covers the complete branch, not only the initial SST-2 run.
[Experiment definitions](../docs/EXPERIMENTS.md) ·
[Machine-readable inventory](../results/handoff/experiment_index.json)

## Saved experimental results

| Study | Completed / expected executed-scope records | Unfinished or infeasible |
|---|---:|---|
| Initial SST-2 | 43 / 45 | Seed 2 random-8/diverse-8 infeasible |
| Multiclass screen + confirmation | 45 / 45 | No missing declared cells; confirmation failed scientifically |
| Six-dataset reproduction + diversity extension, k=32 | 180 / 180 | Wider-budget reproduction remains planned |
| Qwen2.5-1.5B generator | 118 / 120 | SST-2 seed 0 random-8/diverse-8 infeasible |
| SmolLM2-1.7B generator | 120 / 120 | None |
| Qwen2.5-3B generator | 120 / 120 | None |
| Phi-3.5-mini generator | 114 / 120 | CoLA seed 1 and SST-2 seeds 1/3 random-8/diverse-8 infeasible |
| **Total** | **740 / 750** | **10 infeasible cells** |

Expected counts refer to the studies actually executed, not every configuration
ever planned. The six-budget paper KD/CoD plan contains 360 cells: 60 k=32 cells
completed, 300 at other budgets unrun. Its additional 120 completed k=32
random/diverse cells belong to the extension. Initial secondary k=16/k=64 studies
also have no reported results.

These are saved metric-record counts. Repeated baseline settings and shared data
mean they are not 740 independent hypothesis tests. Each study retains its
`status.json`, per-run configuration, and summary missing-seed information.

## Software and handoff checks

The integrity suite is in [diverse_cod/tests](../diverse_cod/tests/). It covers
data separation and sampling, generation/retry provenance, eligibility and
selection, distillation integrity, paired analysis, configuration inheritance,
and output isolation. The handoff suite passed in a clean CPU environment; the
[validation record](validation.md) and its machine-readable log give the final
test count. The earlier report's “23 tests” was historical.

Commands for repeating software checks, evidence/link validation, CPU analysis,
saved-data replay, and full GPU runs are in the
[reproduction guide](reproducibility.md). Results of a fresh dependency install
and full-suite retraining must not be inferred from a passing unit-test suite.

The committed environment CUDA smoke result documents the original machine's
successful forward/backward execution. It is not a guarantee that another
machine has the same driver or hardware support.

## Evidence included

The [evidence manifest](../evidence/manifest.json) records hashes and source paths
for portable provenance, diagnostics, qualitative audits, evaluation inputs, and
training inputs for all 740 saved student runs. Full model weights and working
generation/representation caches are omitted. The
[artifact guide](../docs/DATA_AND_ARTIFACTS.md) explains which checks can run
offline and which require downloads or regeneration.
