# Extending the experiments

[Study definitions](EXPERIMENTS.md) · [Reproduction guide](../reports/reproducibility.md)

Keep the completed studies as a baseline. State a new question, create a named
config, choose separate output paths, and record the comparison and success
criterion before evaluating new seeds.

## Worked example: new primary seeds

Create `diverse_cod/config/primary_more_seeds.json`:

```json
{
  "extends": "primary.json",
  "experiment": "diverse_cod_primary_new_seeds_v1",
  "datasets": ["sst2"],
  "budgets": [32],
  "seeds": [5, 6, 7, 8, 9],
  "conditions": ["cod", "random_8", "diverse_8"]
}
```

Run with new outputs:

```bash
.venv-diverse-cod/bin/python -m diverse_cod.run_experiments \
  --config diverse_cod/config/primary_more_seeds.json --stage all \
  --results-dir runs/primary_more_seeds \
  --artifacts-dir artifacts/primary_more_seeds
.venv-analysis/bin/python -m diverse_cod.analyze \
  --root runs/primary_more_seeds --output runs/primary_more_seeds/analysis \
  --expected-seeds 5 6 7 8 9
```

Config inheritance is recursive: mappings merge, lists replace; cycles are
rejected. Relative `extends` paths resolve from the child config's directory.
CLI output overrides avoid modifying archived results; `--artifacts-dir` also
remaps local teacher paths. Merely changing `artifacts_dir` inside an inherited
JSON does not automatically rewrite its inherited `teacher_models` paths.

Pass `--expected-seeds` when analyzing a different seed set; it controls
missing-seed and pairing-completeness accounting. The runner passes its configured
seeds automatically. Historical CSV column names containing “primary” are retained
for compatibility, but their values follow the supplied expected seeds.

## Where to change things

| Change | Files / responsibilities |
|---|---|
| New dataset | [data.py](../diverse_cod/data.py): source, revision, labels, filters, splits; add CLI choices, config `dataset_settings`, teacher mapping |
| New generator | New config inheriting the relevant protocol; pin model/revision, precision, prompt/decode settings; inspect [generate.py](../diverse_cod/generate.py) |
| New eligibility rule | [validate_cfe.py](../diverse_cod/validate_cfe.py), [select.py](../diverse_cod/select.py), and recorded `require_teacher_flip` policy |
| New selector/control | [select.py](../diverse_cod/select.py), condition definitions in [data.py](../diverse_cod/data.py), assembly in [run_experiments.py](../diverse_cod/run_experiments.py) |
| New loss/training schedule | [distill.py](../diverse_cod/distill.py); record every changed optimizer/loss parameter |
| Teacher training | [train_teacher.py](../diverse_cod/train_teacher.py); keep selection on development data |
| New metric or figure | [evaluate.py](../diverse_cod/evaluate.py), [analyze.py](../diverse_cod/analyze.py), study-specific aggregation |
| New data/config behavior | Appropriate regression test in [tests/](../diverse_cod/tests/) |

## Comparisons worth running

A distance/confidence-matched random selector can test whether angular spread
adds value after controlling obvious candidate-quality differences. A target-class
balanced selector can test whether a geometry-only intervention misses class
coverage. A blinded semantic audit can test whether teacher flips and surface
checks correspond to useful counterfactual edits.

Change one stated intervention at a time. Retain matched anchor seeds and candidate
pools when comparing selectors. A new generator requires its own generation cache;
do not let old outputs masquerade as results of the new model. Freeze final
evaluation use and report all attempted conditions, including infeasibility.

## Budgets and model changes

The original reproduction's unrun broad KD/CoD plan is now explicit in
[paper_reproduction_all_budgets.json](../diverse_cod/config/paper_reproduction_all_budgets.json).
Its existence is not evidence of execution. CLI budgets accept multiples of eight
at least eight; inspect each condition's actual real/total counts.

Development sampling is explicit: primary uses balanced sampling and later
studies use proportional sampling. Changing this setting changes the dataset
partition and requires a new artifact directory.

Prompts are versioned: primary SST-2 uses the historical sentiment v1; later
studies use multiclass v2. A prompt change is an experimental intervention:
record a new version and use new generation caches. Do not silently apply the
latest prompt to an old study.

Changing the generator affects both quality and cost. Preserve requested labels,
teacher agreement, rejection reasons, retries, and token-limit rates. If comparing
generator families, use the same frozen teacher checkpoints and downstream setup.
Changing dataset filters creates a new benchmark definition and must be named in
its report.

## Checks before reporting a new result

Run the relevant integrity tests and verify train/dev/eval separation, exact
budgets, shared random/diverse pools, and complete expected-seed accounting.
Inspect per-seed accuracy and macro-F1 for collapse. Report paired contrasts and
uncertainty, not only the best mean. Save the config, source commit, model/data
revisions, and failed attempts with the result.

Recompute tables and figures from saved machine-readable outputs, then update a
new report with its own scope and limits. Keep historical study files intact.
