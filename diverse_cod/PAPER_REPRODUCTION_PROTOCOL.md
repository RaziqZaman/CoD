# CoD local reproduction: protocol and executed scope

The original plan targeted the KD and KD+CoD rows of Table 1 of Hamman et al.,
*Few-Shot Knowledge Distillation of LLMs With Counterfactual Explanations*
(NeurIPS 2025), across six datasets, budgets 8/16/32/64/128/512, and seeds 0–4.
KD uses `k` real examples; CoD uses `k/2` real anchors and one CFE per anchor.

**Executed scope:** the reported benchmark contains **budget 32 only**, all six
datasets, five seeds, and six conditions: KD, CoD, random-8, diverse-8, random-4,
diverse-4. There are 180 completed records: 60 paper-core KD/CoD cells and 120
extension cells. The remaining 300 paper-core cells at other budgets were not
run as a reported suite. The
[main config](config/paper_reproduction.json) now describes this executed subset;
[the separate all-budgets config](config/paper_reproduction_all_budgets.json)
preserves the broader plan for future work.

## Fixed implementation

- Teachers use released-trainer sampling: shuffle with seed 0 and cap training
  sets larger than 5,000 at 5,000. Manifests record source/selected counts and cap.
- Teacher architecture: DeBERTa-v3-base; eight epochs and effective batch 32
  except recorded dataset overrides. SST-2 uses the compatible pinned public
  checkpoint. Local teacher checkpoints are selected on development data.
- Student: DeBERTa-v3-small; ten epochs, batch 8, learning rate 5e-5, KD weight 20,
  temperature 2, and hard-label CE plus teacher-to-student KL.
- Data: balanced nested anchor sets; held-out public validation/test labels do
  not select CFEs, retries, or student checkpoints. Preprocessing includes
  IMDB ≤300 characters, Amazon content ≤60, Yelp ≤250 with middle ratings removed.
  See [data definitions](../docs/DATA_AND_ARTIFACTS.md).
- **Executed CFE policy:** generated text must pass surface quality checks.
  The requested counterfactual class supplies the hard label.
  **Teacher flips are not required** (`require_teacher_flip=false`); predictions
  and target agreement are retained as diagnostics.
- KD and the five CFE arms have equal total student budgets. Random and diverse
  arms at the same allocation receive identical eligible pools.

## Generator substitution and historical attempts

The original GPT-4o-generated CFE set was unavailable to this execution, so the
study substitutes pinned local Qwen2.5-3B-Instruct. This is a documented local
reproduction of the training/data recipe, not exact regeneration of Table 1.
The fixed student schedule follows the paper-oriented configuration, which
differs from some released scripts.

An earlier stricter teacher-verified attempt left 35/256 Amazon seed-0 anchors
infeasible after 40 attempts. It is retained as generation provenance, not evidence
that the wider student benchmark was completed. The nominal-label benchmark and
the initial teacher-verified SST-2 study are separate protocols.

## Reporting

Report every cell within the executed scope, five-seed means and sample SD,
and seed-paired CoD−KD and diverse−random contrasts. Intervals are exploratory.
The original wider plan also called for paper-number comparisons; the committed
local tables do not claim that all planned budget-level comparisons were done.

[Observed tables and figures](../results/paper_reproduction/analysis/results.md) ·
[Complete study catalog](../results/handoff/headline_results.md) ·
[Exact run commands](../reports/reproducibility.md)
