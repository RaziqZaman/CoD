# Original repository and method audit

**Historical audit:** this records the pre-implementation review and proposed
choices, not the final branch status. Later experiments adopted the short-review
filters described in the [current data guide](../docs/DATA_AND_ARTIFACTS.md),
including IMDB ≤300 characters. Use the [research report](research_report.md)
and [execution status](execution_status.md) for completed work.

Audited 2026-11-05, before implementation. Original Git revision:
`355b1f0167919d6fc2f31335196726557601c78b` (clean `main`).

The audit covered the README, complete dependency manifest, all files under
`cfx-generator/`, `scripts_cfx/`, `models/ted_deberta_v2/`, and the five Python
trainers under `text-classification/`. Original files are preserved.

## Faithful components and reuse boundary

`text-classification/ted_no_trainer.py:897-935` implements

```
CE(student_logits, hard_labels)
+ kl_alpha * T**2 * KL(softmax(teacher_logits/T) || softmax(student_logits/T))
+ mse_alpha * layer_MSE
```

with `T=2`, PyTorch `batchmean` KL, detached teacher outputs, and teacher in
`eval()` mode. The standard KD setting is `kl_alpha=20`, `mse_alpha=0`, and
`filter_disabled=True`. This mathematical loss and task/model architecture
are the appropriate reusable core. A modern runner can cache teacher logits
before student training without changing this objective.

The optional original LWD/TED path remains available in the unmodified legacy
code. It aligns intermediate teacher states with student filter outputs,
using `teacher_filter_interval` to choose teacher layers and mean-squared error
averaged across selected student layers. `models/ted_deberta_v2/` subclasses
Transformers internals, including `ContextPooler` and encoder classes; these
version-sensitive imports make blind upgrades unsuitable for legacy TED.

## Original executable settings

| Source | Settings |
|---|---|
| `scripts_cfx/run.sh` | student `microsoft/deberta-v3-small`; teacher `cliang1453/deberta-v3-base-sst2`; batch 8; max length 256; learning rate 6e-5; 75 epochs; linear decay; zero warmup; FP16; KL 20 |
| `scripts_cfx/run_seed.sh` | xsmall student; local fine-tuned teacher; 100 epochs; seeds 0–4; otherwise broadly similar; launches Qwen-named trainer |
| `scripts_cfx/train-teacher.sh` | 6 epochs, learning rate 2e-5, batch 8, max length 256; currently selects Qwen 7B, with DeBERTa alternative commented out |
| `scripts_cfx/learn_ted_filters.sh` | 50 epochs, learning rate 2e-5, batch 8, seed 0 |

The trainer uses AdamW with default betas/epsilon, zero weight decay by default,
and evaluates every epoch. `--save_best` selects maximum validation accuracy;
in the student trainer it records best metrics rather than saving the
corresponding student checkpoint. Comparing those maxima to final-epoch
held-out results is not an exact protocol match.

## Paper versus released scripts

[Paper, Appendix C](https://arxiv.org/html/2510.21631v1#A3) describes students
trained for 10 epochs, batch 8, learning rates searched from 1e-5 to 5e-5,
Adam betas (0.9, 0.98), epsilon 1e-6, no weight decay, linear decay, and KL
weight 20. Teachers use eight epochs, learning rate 2e-5, and batch 32 or 64.
The generator is `gpt-4o-2024-11-20`; the described method checks teacher flips
and keeps input–CFE pairs in each minibatch. The released scripts differ in
training duration, optimizer settings, flip checking, and batching.

For published context only, the DeBERTa-small SST-2 k=32 table reports KD
0.757±0.063 and CoD 0.821±0.013; the corresponding IMDB entries are 0.875±0.027
and 0.890±0.011. These are paper results, never local execution evidence.
Replacing the generator and selecting a transparent fixed training schedule
constitute method reproduction and a new hypothesis test, not exact numerical
replication. Directional cosine separation does not establish Hausdorff
boundary coverage.

## Data and scientific-integrity issues

- `cfx-generator/utils.py` chooses balanced class-specific shuffled prefixes.
  Clean data uses k anchors, while CFE data uses k/2 anchors and one generated
  row per anchor. Prefixes are nested as sets across budgets for a given seed.
- SST-2 uses GLUE training/validation/test directly. Test labels are unavailable.
  Student evaluation uses the validation split; repeated epoch selection on
  that split makes it a development set, not untouched final evaluation.
- IMDB filters every split to at most 300 **characters**, renames official test
  to validation and unsupervised to test. The student then deletes test. This
  yields a short-review benchmark, not standard full-review IMDB. The new
  implementation must document any choice to retain full reviews instead.
- The local new evaluation protocol should keep development decisions separate
  from held-out reporting, never inspect evaluation labels to select CFEs,
  and test identifier/text overlap. A pretrained SST-2 teacher has limited
  published training/selection provenance; any inherited validation-selection
  dependence must be disclosed rather than described as absent.
- The generator assumes a successful instruction response is a valid CFE and
  assigns `1 - original_label`; it never verifies teacher predictions. It has
  no deduplication, malformed-output checks, or semantic validation.
- The second `generate_counterfactuals` definition overrides the first.
  The generated index expression `len(train)+len(new_data)-1` can collide with
  existing indices. Failed responses are skipped, silently shrinking budgets.
- SST-2/IMDB map 0 to negative and 1 to positive. Teacher checkpoint mappings
  must be explicitly checked; generic LABEL_0/LABEL_1 requires documented
  dataset/checkpoint provenance rather than guessing from evaluation labels.
- Independent shuffling of concatenated rows does not enforce the paper's
  paired minibatches. New grouped batching or its departure must be documented.

## Execution issues to avoid inheriting

- Requirements contain absolute conda-build paths and an old CUDA stack.
  They are not reproducible on this workstation. Build a separate environment.
- Legacy scripts assume four GPUs and launch many concurrent jobs. The requested
  execution must serialize generator, teacher scoring, and student training on
  GPU 0, with local logging and no WANDB/API authentication.
- Gradient accumulation tests `step % accumulation == 0`, stepping on the first
  batch when accumulation exceeds one. Correct condition uses `(step+1)` and
  handles the final partial accumulation group.
- Legacy paths can share output directories across clean/CFE configurations;
  new run IDs should incorporate dataset, seed, budget, condition, and config
  fingerprint to prevent accidental reuse or overwriting.
- Resumption should preserve model, optimizer, scheduler, RNG state and progress;
  generated candidates and teacher predictions should be cached separately.

## Recommended comparison protocol

Use a fixed, predeclared student schedule for all six k=32 conditions, paired
seeds, nested balanced anchors, and identical eligible candidate pools for
random versus diverse selection. Preserve exact sample budgets or mark a
condition infeasible. Report real-only controls separately because their total
budgets differ. Final-epoch evaluation avoids student checkpoint selection on
held-out labels. Include candidate failure accounting, selection metadata,
training-example IDs, label mapping, model revisions, and actual execution
status in the new artifacts. Do not interpret a nonsignificant difference as
equivalence or extrapolate precise label efficiency between sparse budgets.
