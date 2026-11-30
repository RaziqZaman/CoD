# Handoff validation

Validated on **2026-11-30** against the local handoff working tree based on
`df56496`. This describes checks actually executed while preparing the branch.
The [machine-readable record](../results/handoff/validation.json) records final
counts and commands; [reproduction instructions](reproducibility.md) repeat them.

## Completed checks

| Check | Observed result | What it establishes |
|---|---|---|
| Fresh CPU analysis environment | Network installation and `pip check` passed | The analysis dependency set installs in a clean environment on this Linux/Python setup |
| Fresh CPU test environment | Network installation, `pip check`, and **47 tests passed** | Software tests run without depending on the existing CUDA environment |
| Evidence verification | 2,288 evidence-file hashes and 740 replay-input selections verified | Portable files match the export manifest and the saved run IDs/budgets |
| Saved-prediction verification | Accuracy, macro-F1, teacher agreement, and evaluation counts recomputed for all 740 records | Published evaluation metrics agree with the packaged predictions and evaluation labels |
| CPU analysis regeneration | Generator downstream/quality CSVs and generated headline outputs reproduced | Aggregate results no longer depend on ignored working artifacts |
| New GPU student replay | Primary SST-2 KD, seed 0: 32 examples, 40 steps, 872 evaluation rows | The saved-input replay performs a new student training run |
| Historical source reconstruction | Original primary split hashes and all 32 seed-0 KD anchor IDs reproduced from the public source | Balanced development sampling restores the historical primary data definition |
| Replay result comparison | Accuracy `0.5791284403669725`; IDs, labels, predictions, and probabilities match the original arrays | This tested run reproduced its saved evaluation on the original compatible GPU setup |
| Corrected source regeneration | Fresh split preparation, teacher scoring, and 40-step student training also reproduce the original arrays and accuracy | The initial experiment's balanced development split and anchor sampling are restored |

A source-only archive with no working artifacts or model cache also passed all
47 tests and all 740 metric checks. All seven study analyses regenerated their
204 PNG/PDF figures and **55 CSV tables**, with every CSV matching byte for byte.
Generator aggregates and the new headline outputs also regenerated identically.

## Scope and remaining limits

The full 740-run suite was **not** retrained for this handoff. Replay inputs exist
for all completed runs. Validation includes the saved-input replay and source-data
regeneration diagnostics detailed in the machine-readable record. An initial
source-based KD diagnostic exposed development-sampling drift (66.63% accuracy);
explicit historical balanced sampling fixed the source split and anchor mismatch.
The final source-run outcomes are recorded separately from the saved-input replay.
Fresh GPU environment installation and full teacher/CFE regeneration are separate
from the clean CPU installation checks. The existing compatible GPU environment
was used for the replay.

Historical teacher manifests omit the base-model SHA. New pins support future
runs but do not prove identical historical teacher weights. Saved-input replay
uses the historical teacher targets and avoids regenerating those teachers.
Different GPUs/software may still change optimization behavior.

The prospective source upload is about **132 MB uncompressed**, including about
**65 MiB** of portable evidence; its largest individual file is about **1.75 MB**.
Measured upload sizes are in the machine-readable record; the verifier reports
current totals after any later edits. No full model weights,
virtual environments, or ignored working caches belong in the package.
The local `dist/github-upload.tar.gz` snapshot, when generated, contains source
files without Git metadata. Upload/publication is a separate action.
