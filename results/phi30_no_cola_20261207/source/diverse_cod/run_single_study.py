"""Single-output paper-prompt CoD controls, with and without a literal teacher flip.

Uses existing originals, teachers, evaluation and student settings. There is no
counterfactual search, surface filtering, cleaning, relabeling or resampling.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time
import traceback

from .run_experiments import dataset_config, load_config
from .run_global_study import load_dataset_inputs, now, sha256_file
from .utils import fingerprint, read_json, write_json

FIELDS = ('generator', 'dataset', 'seed', 'policy', 'condition')
TERMINAL = {'completed', 'infeasible'}
TRAINING_KEYS = ('student_model', 'student_revision', 'max_length', 'epochs',
                 'train_batch_size', 'gradient_accumulation', 'learning_rate',
                 'weight_decay', 'adam_betas', 'adam_epsilon', 'temperature',
                 'kl_alpha', 'max_grad_norm', 'eval_batch_size', 'label_names')


def planned_cells(study):
    return [dict(generator=g, dataset=d, seed=s, policy=p, condition='cod_single', status='pending')
            for g in study['generator_configs'] for d in study['datasets']
            for s in study['seeds'] for p in study['policies']]


def cell_key(row):
    return tuple(row[k] for k in FIELDS)


def cell_path(root, row):
    return (Path(root) / row['generator'] / row['policy'] / row['dataset'] /
            'k32' / f"seed{row['seed']}" / row['condition'])


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Frozen input changed: {path}')
    else:
        write_json(path, value)


def historical_control_condition(study):
    condition = study.get('historical_control_condition', 'cod')
    if condition not in ('cod', 'kd'):
        raise ValueError('Historical control condition must be cod or kd')
    return condition


def initialize(study):
    if (study['budget'], study['original_count'], study['policies']) != (
            32, 16, ['unchecked', 'flip_checked']):
        raise ValueError('This protocol requires 16+16 and both declared policies')
    historical_control_condition(study)
    root = Path(study['results_dir'])
    freeze_json(root / 'config.json', study)
    files = ['diverse_cod/run_single_study.py', 'diverse_cod/generate_single.py',
             'diverse_cod/generate.py', 'diverse_cod/run_global_study.py',
             'diverse_cod/run_experiments.py', 'diverse_cod/distill.py',
             'diverse_cod/evaluate.py', 'diverse_cod/validate_cfe.py',
             'diverse_cod/data.py', 'diverse_cod/select.py', 'diverse_cod/utils.py']
    for name in study['generator_configs'].values():
        path = Path(name).resolve()
        while True:
            relative = str(path.relative_to(Path.cwd()))
            if relative not in files:
                files.append(relative)
            parent = read_json(path).get('extends')
            if not parent:
                break
            path = (path.parent / parent).resolve()
    hashes = {p: sha256_file(p) for p in files}
    provenance = root / 'provenance.json'
    if provenance.exists():
        if read_json(provenance)['source_hashes'] != hashes:
            raise ValueError('Frozen experiment source changed; do not mix implementations')
    else:
        for name in files:
            dest = root / 'source' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(name, dest)
        write_json(provenance, dict(created_at=now(), source_hashes=hashes,
                   git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                   protocol=study['protocol']))
        write_json(root / 'environment.json', dict(python=platform.python_version(),
                   platform=platform.platform(), packages={name: importlib.metadata.version(name)
                   for name in ('torch', 'transformers', 'accelerate', 'bitsandbytes', 'numpy')},
                   gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                                '--format=csv,noheader'], text=True).strip()))
    previous = read_json(root / 'status.json')['runs'] if (root / 'status.json').exists() else []
    saved = {cell_key(row): row for row in previous}
    return {cell_key(row): saved.get(cell_key(row), row) for row in planned_cells(study)}


def make_config(study, generator, dataset):
    from .generate_single import PROMPT_VERSION
    cfg = dataset_config(load_config(study['generator_configs'][generator]), dataset)
    cfg.update(artifacts_dir=str(Path(study['artifacts_dir']) / generator),
               results_dir=str(Path(study['results_dir']) / generator),
               teacher_cache_dir=str(Path(study['artifacts_dir']) / generator / 'teacher_cache' / dataset),
               prompt_version=PROMPT_VERSION, generation_temperature=0.0,
               generation_top_p=1.0, generation_candidates=1, generation_max_rounds=1,
               generation_do_sample=False, source_label_policy='ground_truth',
               require_teacher_flip=False, save_student=False)
    return cfg


def flip_audit(originals, counterfactuals):
    if len(originals) != len(counterfactuals):
        raise ValueError('Need exactly one counterfactual per original')
    audit = []
    for anchor, cfe in zip(originals, counterfactuals):
        if str(cfe['anchor_id']) != str(anchor['id']):
            raise ValueError('Counterfactual owner/order mismatch')
        if cfe['label'] != 1 - anchor['label'] or cfe['source_label'] != anchor['label']:
            raise ValueError('Counterfactual must retain opposite supplied-label hard target')
        if cfe['text'] != cfe['raw_generation']:
            raise ValueError('Generator output was edited')
        audit.append(dict(anchor_id=str(anchor['id']), counterfactual_id=cfe['id'],
                     original_teacher_prediction=int(anchor['teacher_prediction']),
                     counterfactual_teacher_prediction=int(cfe['teacher_prediction']),
                     teacher_flip=cfe['teacher_prediction'] != anchor['teacher_prediction'],
                     requested_target_agreement=cfe['teacher_prediction'] == cfe['label'],
                     source_label=int(anchor['label']), target_label=int(cfe['label'])))
    return audit


def training_records(frozen, policy, total=32):
    if policy not in ('unchecked', 'flip_checked'):
        raise ValueError('Unknown flip policy')
    audit = flip_audit(frozen['originals'], frozen['counterfactuals'])
    records = copy.deepcopy(frozen['originals'] + frozen['counterfactuals'])
    if len(records) != total or len({r['id'] for r in records}) != total:
        raise ValueError('Incorrect training budget or duplicate IDs')
    if policy == 'flip_checked' and not all(r['teacher_flip'] for r in audit):
        raise ValueError('A generated output did not flip the teacher; fixed budget is infeasible')
    # Duplicated/empty/malformed TEXT is intentionally retained in this control.
    return records


def check_archived_controls(study, generator, dataset, originals_by_seed, cfg):
    # An extension can use its matched 32-original KD run as the reference;
    # generating an unrelated pooled CoD baseline is not required. Existing
    # studies retain their archived CoD reference unless explicitly configured.
    condition = historical_control_condition(study)
    for seed, originals in originals_by_seed.items():
        path = Path(study['historical_results']) / generator / dataset / 'k32' / f'seed{seed}' / condition
        old = read_json(path / 'run.json')
        if condition == 'kd' and (old.get('condition') != 'kd' or old.get('real_count') != 32
                                  or old.get('total_count') != 32 or len(old['training_ids']) != 32):
            raise ValueError('Archived KD control must contain exactly 32 originals')
        if old['training_ids'][:16] != [r['id'] for r in originals[:16]]:
            raise ValueError(f'Original order differs from archived {condition.upper()}')
        for key in TRAINING_KEYS:
            if old['config'].get(key) != cfg.get(key):
                raise ValueError(f'Archived training setting differs: {key}')


def prepare_dataset(study, generator, dataset, originals_by_seed, cfg):
    from .generate_single import generate_single
    from .generate import quality_failure
    from .validate_cfe import TeacherScorer
    base = Path(study['artifacts_dir']) / generator
    identities = {}
    for seed in study['seeds']:
        for row in originals_by_seed[seed][:16]:
            aid = str(row['id'])
            if aid in identities and identities[aid] != row:
                raise ValueError('Same original ID has inconsistent content across seeds')
            identities[aid] = row
    signatures = {seed: fingerprint(dict(study=study, generator=generator, dataset=dataset,
                                       seed=seed, originals=originals_by_seed[seed][:16], config=cfg))
                  for seed in study['seeds']}
    frozen = {}
    for seed in study['seeds']:
        path = base / 'scored' / dataset / f'seed{seed}.json'
        if path.exists():
            saved = read_json(path)
            if (saved['signature'] != signatures[seed] or
                    saved['records_sha256'] != fingerprint(saved['originals'] + saved['counterfactuals'])):
                raise ValueError('Frozen single-output inputs changed')
            if saved['flip_audit'] != flip_audit(saved['originals'], saved['counterfactuals']):
                raise ValueError('Frozen flip audit changed')
            frozen[seed] = saved
    if len(frozen) == len(study['seeds']):
        return frozen
    # Shared originals across seeds are generated once and reused, with a fixed
    # full-dataset batching order independent of the requested training subset.
    raw = generate_single(list(identities.values()), base / 'generation' / dataset, cfg)
    with TeacherScorer(cfg['teacher_models'][dataset], cfg, cache_dir=cfg['teacher_cache_dir']) as scorer:
        scored = scorer.score(raw, include_representation=False)
    by_anchor = {str(row['anchor_id']): row for row in scored}
    if len(by_anchor) != len(identities):
        raise ValueError('Generation did not return one output for every original')
    for seed in study['seeds']:
        if seed in frozen:
            continue
        originals = originals_by_seed[seed][:16]
        cfes = [by_anchor[str(row['id'])] for row in originals]
        saved = dict(signature=signatures[seed], records_sha256=fingerprint(originals + cfes),
                     originals=originals, counterfactuals=cfes, flip_audit=flip_audit(originals, cfes),
                     diagnostics=[dict(anchor_id=str(a['id']), counterfactual_id=c['id'],
                                  quality_failure=quality_failure(a['text'], c['text']))
                                  for a, c in zip(originals, cfes)], created_at=now())
        freeze_json(base / 'scored' / dataset / f'seed{seed}.json', saved)
        frozen[seed] = saved
    return frozen


def run(study, generators=None, datasets=None, seeds=None, stage='all'):
    states = initialize(study)
    root = Path(study['results_dir'])
    started = time.perf_counter()
    def save_status():
        write_json(root / 'status.json', dict(experiment=study['experiment'], updated_at=now(),
                   planned=len(states), counts=dict(Counter(r['status'] for r in states.values())),
                   runs=list(states.values())))
    save_status()
    if stage == 'plan':
        return
    for generator in generators or study['generator_configs']:
        for dataset in datasets or study['datasets']:
            relevant = [r for r in states.values() if r['generator'] == generator and r['dataset'] == dataset
                        and (seeds is None or r['seed'] in seeds)]
            if all(r['status'] in TERMINAL for r in relevant):
                continue
            cfg = make_config(study, generator, dataset)
            freeze_json(root / generator / dataset / 'resolved_config.json', cfg)
            originals_by_seed, evaluation, _ = load_dataset_inputs(study, generator, dataset)
            check_archived_controls(study, generator, dataset, originals_by_seed, cfg)
            print(json.dumps(dict(stage='dataset', generator=generator, dataset=dataset, at=now())), flush=True)
            frozen_by_seed = prepare_dataset(study, generator, dataset, originals_by_seed, cfg)
            if stage == 'generate':
                continue
            for row in relevant:
                if row['status'] in TERMINAL:
                    continue
                frozen = frozen_by_seed[row['seed']]
                out = cell_path(root, row)
                failed = [r['anchor_id'] for r in frozen['flip_audit'] if not r['teacher_flip']]
                row.update(started_at=now(), flip_count=16 - len(failed))
                if row['policy'] == 'flip_checked' and failed:
                    row.update(status='infeasible', nonflipping_anchor_ids=failed,
                               error='Single generated output did not flip teacher for every original',
                               finished_at=now())
                    write_json(out / 'failure.json', row)
                    save_status()
                    continue
                row['status'] = 'running'
                save_status()
                try:
                    records = training_records(frozen, row['policy'])
                    metadata = {k: row[k] for k in FIELDS}
                    metadata.update(prompt='paper_single', budget=32, real_count=16, total_count=32,
                                    frozen_signature=frozen['signature'],
                                    frozen_records_sha256=frozen['records_sha256'], flip_count=row['flip_count'])
                    freeze_json(out / 'training.json', records)
                    freeze_json(out / 'selection.json', dict(metadata=metadata,
                                training_sha256=fingerprint(records), training_ids=[r['id'] for r in records]))
                    from .distill import distill
                    fit_started = time.perf_counter()
                    metrics = distill(records, evaluation,
                                      dict(cfg, require_teacher_flip=row['policy'] == 'flip_checked'), out, metadata)
                    row.update(status='completed', accuracy=metrics['accuracy'], macro_f1=metrics['macro_f1'],
                               wall_seconds=time.perf_counter() - fit_started,
                               metrics_path=str(out / 'metrics.json'), finished_at=now())
                except Exception as exc:
                    row.update(status='failed', error=str(exc), traceback=traceback.format_exc(), finished_at=now())
                    write_json(out / 'failure.json', row)
                    save_status()
                    raise
                save_status()
                print(json.dumps(dict(stage='result', **row)), flush=True)
    save_status()
    write_json(root / 'last_invocation.json', dict(finished_at=now(), seconds=time.perf_counter() - started,
               generators=generators, datasets=datasets, seeds=seeds, stage=stage))
    if all(r['status'] in TERMINAL for r in states.values()):
        write_json(root / 'completion.json', dict(finished_at=now(), planned=len(states),
                   counts=dict(Counter(r['status'] for r in states.values()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='diverse_cod/config/paper_single_240.json')
    parser.add_argument('--generators', nargs='+')
    parser.add_argument('--datasets', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--stage', choices=['plan', 'generate', 'all'], default='all')
    args = parser.parse_args()
    study = read_json(args.config)
    for field, allowed in [('generators', study['generator_configs']), ('datasets', study['datasets']),
                           ('seeds', study['seeds'])]:
        values = getattr(args, field)
        if values is not None and (not values or not set(values) <= set(allowed)):
            parser.error(f'Unknown {field}: {values}')
    run(study, args.generators, args.datasets, args.seeds, args.stage)


if __name__ == '__main__':
    main()
