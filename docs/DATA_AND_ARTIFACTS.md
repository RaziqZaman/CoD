# Data, labels, and artifacts

[Reproduction guide](../reports/reproducibility.md) ·
[Evidence manifest](../evidence/manifest.json)

## Dataset definitions

These are the implemented datasets, including filters. Report their names with
the preprocessing; short-review experiments are not full-review benchmarks.

| Dataset | Source / evaluation split | Important preprocessing |
|---|---|---|
| SST-2 | GLUE SST-2; public validation | Labeled train supplies train/dev; hidden-label test is not evaluated |
| CoLA | GLUE CoLA; public validation | Binary acceptability; inspect macro-F1 alongside accuracy |
| IMDB | Stanford IMDB; official labeled test | Replace HTML `br` tags; retain reviews **at most 300 characters** |
| Amazon | Amazon Polarity; official test | Content text (without title); retain text **at most 60 characters** |
| Yelp | Yelp Review Full; official test | Retain **at most 250 characters**; ratings 1/2 → negative, 4/5 → positive; remove rating 3 |
| Sentiment140 | Stanford Sentiment140; labeled test | Negative/positive labels; source revision records the parquet-compatible dataset source |
| AG News | AG News; official test | Four topic classes; development drawn from train |
| Emotion | dair-ai/emotion | Six classes; official development and test splits |
| TREC | lukasgarbas/trec; official test | Six coarse classes; source train/validation combined before creating development |

The exact transformation, IDs, and class mappings are in
[data.py](../diverse_cod/data.py). Normalized exact duplicates are removed with
evaluation > development > train priority. Dataset source SHAs, fingerprints,
split hashes, removals, class counts, and sample counts are preserved in
[evidence/provenance](../evidence/provenance/). Current configs pin the source
revision for future regeneration. Model input truncation is separately fixed at
256 tokens.

The primary SST-2 preparation produced 65,978 train / 1,000 development / 872
evaluation examples. Its development set uses balanced sampling (500 per class).
Later studies use proportional development sampling; later SST-2 has 442/558
examples by class. Configs explicitly preserve these sampling policies. Consult
each study's own manifest rather than assuming the same split across studies.
Data-cache schema 2 records the sampling policy explicitly. Ambiguous legacy
caches without matching schema/sampler metadata are rejected; use fresh artifact
directories for source regeneration. Saved-input replay does not use those caches.

## CFE label policy

| Study | Candidate label | Is a teacher flip required? |
|---|---|---|
| Initial SST-2 | Requested opposite class after validation | Yes |
| Multiclass boundary | Requested different class after validation | Yes |
| Six-dataset reproduction | Requested counterfactual class | No; teacher agreement is diagnostic |
| Generator robustness | Requested counterfactual class | No; teacher agreement is diagnostic |

Random/diverse pairs share the eligible pool within each study. Nominal-label
CFEs can disagree with the teacher. Such disagreement is retained as a measured
diagnostic, not reinterpreted as a verified flip. Neither policy substitutes for
human checking of semantic faithfulness.

## What a completed run contains

Under `results/<study>/<dataset>/k32/seedN/<condition>/`:

| File | Meaning |
|---|---|
| `run.json` | Dataset, seed, condition, resolved configuration, run signature, recorded provenance |
| `metrics.json` | Final evaluation metrics, budgets, timing, memory, selection diagnostics |
| `selection.json` | Selected example IDs and pool/geometry statistics |
| `train.jsonl` | Optimization/loss trace; **not** the input training dataset |

At study level, `status.json` records attempts and infeasibility; `analysis/`
contains per-run CSVs, means/SDs, paired contrasts, missing-seed information, and
figures. Root `config.json` can represent the most recent invocation, so per-run
configs and phase-specific protocols are authoritative for historical scope.

## Portable evidence included in Git

[evidence/manifest.json](../evidence/manifest.json) lists source paths and SHA-256
hashes. The evidence package includes:

- **Provenance:** dataset and teacher-training manifests, original revision and
  split metadata, and generation provenance.
- **Candidate diagnostics:** compact rows needed to regenerate the generator
  quality summaries without full teacher representations.
- **Qualitative audits:** saved example audits for inspecting text behavior.
- **Replay inputs:** `evidence/replay/<study>/<dataset>/evaluation.json.gz` and
  `.../k32/seedN/<condition>/training.json.gz`, with actual text, labels, IDs,
  and teacher targets for all 740 completed student records.
- **Saved predictions:** sufficient for the handoff verifier to recompute the
  recorded evaluation metrics.

Evaluation rows are shared within each study/dataset rather than duplicated per
condition. The replay command reads the matching evidence automatically. The
manifest is the precise file inventory; do not infer availability from a path
mentioned in an old machine log.

## Working artifacts omitted from Git

The original `artifacts/` directory contains large working data, generation
pools, teacher vectors/logits caches, teacher weights, and intermediate files.
Student weights, training checkpoints, and full source datasets are also omitted.
They can be regenerated by the full pipeline. No unpublished artifact download
is required for CPU analysis or saved-data student replay.

Full teacher/generator regeneration is a different reproducibility tier from
student replay. Historical teacher-training manifests omit the base-model SHA;
the newly pinned SHA comes from the available cache and is a future rerun pin,
not proof of the original teacher's exact base revision. Replay preserves the
historical teacher targets and avoids this source of variation.

Read the [validation record](../reports/validation.md) for the measured package
size, checks actually run, and remaining limits.
