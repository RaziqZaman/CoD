# Portable experiment evidence

This directory is part of the GitHub upload. It closes the gap between the saved
result tables and the ignored workstation caches. It contains evidence for all
740 published student result records, including exact selected training inputs,
frozen teacher logits, evaluation inputs, and per-example student predictions.

The [manifest](manifest.json) lists 2,288 exported files, their SHA-256 checksums,
original source paths/checksums, and a replay index. Those source paths describe
the original workstation; consumers do **not** need an `artifacts/` directory.
The exports total approximately 64.7 MiB, excluding the manifest and this guide.

| Path | Purpose |
|---|---|
| `provenance/` | Original dataset split, teacher, generation, and validation manifests; original wording is retained even when historical descriptions are incomplete. |
| `audits/` | Qualitative CFE audit CSVs, with source texts and generated examples. These are automatic audit exports, not completed human annotations. |
| `*/validated/*/seed*/candidate_diagnostics.json` | Every saved candidate's text, rejection/validity status, requested and teacher labels, edit distance, and compact generation provenance. |
| `replay/` | Gzip JSON training/evaluation inputs with exact texts, labels, and teacher logits. |
| `predictions/` | Original NumPy prediction archives for recomputing all reported accuracy, macro-F1, and teacher agreement values. |

The source dataset IDs, revisions, split hashes, and transformations are recorded
in the provenance manifests and explained in the [data guide](../docs/DATA_AND_ARTIFACTS.md).
Data and generated examples retain their source attribution; this package does
not assign a new license to third-party datasets or model outputs.

## Verify and use

From the repository root, without model downloads:

```bash
python3 scripts/verify_handoff.py
bash scripts/setup_diverse_cod.sh --analysis
.venv-analysis/bin/python scripts/verify_handoff.py --metrics
.venv-analysis/bin/python -m diverse_cod.analyze_generator_suite --section all
.venv-analysis/bin/python -m diverse_cod.summarize_studies
```

To replay one student from the saved inputs, install the GPU environment and run:

```bash
.venv-diverse-cod/bin/python -m diverse_cod.replay \
  --run results/primary/sst2/k32/seed0/kd \
  --output runs/replay-primary-kd
```

Only the pinned public student needs downloading for this replay. Teacher and
generator weights are unnecessary. Replay signatures differ because unused
hidden vectors have been removed; the saved training texts, labels, logits,
order, and hyperparameters are retained. Matching metrics on one device does
not promise identical floating-point results on every environment.

## What requires regeneration

The package excludes model weights, optimizer checkpoints, hidden representation
vectors, full source training splits, and unselected generation prompt bodies.
To choose a new set of CFEs using a different representation or selector, use the
[full regeneration workflow](../reports/reproducibility.md) and
[extension guide](../docs/EXTENDING.md). Compact diagnostic exports cannot serve
as full representation caches. Original locally trained teacher weights are not
distributed; their exact historical base-model revision was not recorded.

The producer can rebuild this package from the original local caches using
`python3 scripts/export_evidence.py`. This is **not** a consumer setup step.
The script deterministically strips unused vectors, preserves nominal labels
for nominal-label studies, includes all selected IDs, copies original prediction
files, and records source checksums. No model weights are copied to Git.
