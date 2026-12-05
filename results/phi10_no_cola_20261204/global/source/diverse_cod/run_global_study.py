"""Isolated, resumable two-prompt/global-selection study using frozen teachers.

python -m diverse_cod.run_global_study --config diverse_cod/config/global_selection_600.json
No paid APIs, test-guided selection, or changes to historical artifacts.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from .data import normalize_text
from .run_experiments import dataset_config, load_config
from .select import eligible_pool, InsufficientCandidates
from .utils import fingerprint, read_json, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def planned_cells(study):
    rows = []
    for generator in study['generator_configs']:
        policies = ['nominal', 'strict'] if generator in study['strict_generators'] else ['nominal']
        for dataset in study['datasets']:
            for seed in study['seeds']:
                for prompt in study['prompts']:
                    for policy in policies:
                        for method in study['methods']:
                            rows.append(dict(generator=generator, dataset=dataset, seed=seed,
                                             prompt=prompt, policy=policy, condition=method,
                                             status='pending'))
    return rows


def cell_key(row):
    return (row['generator'], row['dataset'], row['seed'], row['prompt'], row['policy'], row['condition'])


def cell_path(root, row):
    return (Path(root) / row['generator'] / row['prompt'] / row['policy'] /
            row['dataset'] / 'k32' / f"seed{row['seed']}" / row['condition'])


def trim_attempts(pools, maximum_index):
    return {aid: [copy.deepcopy(row) for row in rows
                  if int(row['generation_metadata']['candidate_index']) < maximum_index]
            for aid, rows in pools.items()}


def sanitize_study_pools(pools, originals, splits):
    """Reject overlap and cross-anchor duplicates for both eligibility policies."""
    forbidden = {normalize_text(row['text']) for row in originals + splits['dev'] + splits['eval']}
    owners = {}
    for aid, rows in pools.items():
        for row in rows:
            potentially_eligible = row.get('valid') is not False or row.get('rejection_reason') in {
                'teacher_nonflip', 'wrong_target_class'}
            if potentially_eligible:
                owners.setdefault(normalize_text(row['text']), set()).add(aid)
    result = copy.deepcopy(pools)
    for rows in result.values():
        for row in rows:
            text = normalize_text(row['text'])
            if text in forbidden:
                row.update(valid=False, rejection_reason='overlap_original_dev_or_eval')
            elif len(owners.get(text, set())) > 1:
                row.update(valid=False, rejection_reason='cross_anchor_duplicate')
    return result


def eligibility_counts(anchors, pools):
    return {policy: {str(a['id']): len(eligible_pool(a, pools.get(a['id'], []), strict))
                     for a in anchors}
            for policy, strict in [('nominal', False), ('strict', True)]}


def copy_cache(source, destination):
    """Copy mutable caches once. All later writes remain in the new study."""
    source, destination = Path(source), Path(destination)
    marker = destination.parent / (destination.name + '.source.json')
    if marker.exists():
        if read_json(marker)['source'] != str(source.resolve()):
            raise ValueError(f'Cache source mismatch: {destination}')
        return
    if source.exists():
        # Existing files may be partial copies from an interrupted initialization.
        # Never overwrite generated files after the source marker is committed.
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        destination.mkdir(parents=True, exist_ok=True)
    write_json(marker, {'source': str(source.resolve()), 'copied_at': now()})


def initialize(study):
    root = Path(study['results_dir'])
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / 'config.json'
    if config_path.exists() and read_json(config_path) != study:
        raise ValueError('Study config changed; use a new result directory')
    write_json(config_path, study)
    source_files = ['diverse_cod/run_global_study.py', 'diverse_cod/global_select.py',
                    'diverse_cod/generate.py', 'diverse_cod/select.py', 'diverse_cod/distill.py',
                    'diverse_cod/validate_cfe.py', 'diverse_cod/data.py', 'diverse_cod/utils.py',
                    'diverse_cod/run_experiments.py']
    for filename in study['generator_configs'].values():
        path = Path(filename).resolve()
        while True:
            relative = str(path.relative_to(Path.cwd()))
            if relative not in source_files:
                source_files.append(relative)
            parent = read_json(path).get('extends')
            if not parent:
                break
            path = (path.parent / parent).resolve()
    hashes = {p: sha256_file(p) for p in source_files}
    provenance_path = root / 'provenance.json'
    if provenance_path.exists():
        if read_json(provenance_path)['source_hashes'] != hashes:
            raise ValueError('Experiment source changed since initialization; do not mix implementations')
    else:
        for path in source_files:
            dest = root / 'source' / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        write_json(provenance_path, {'created_at': now(), 'git_commit': commit,
                                   'source_hashes': hashes, 'protocol': study['protocol']})
    previous = read_json(root / 'status.json')['runs'] if (root / 'status.json').exists() else []
    existing = {cell_key(row): row for row in previous}
    return {cell_key(row): existing.get(cell_key(row), row) for row in planned_cells(study)}


def load_dataset_inputs(study, generator, dataset):
    source = Path(study['source_root']) / generator
    data_path = source / 'data' / dataset / 'splits.json'
    manifest_path = source / 'data' / dataset / 'manifest.json'
    splits = read_json(data_path)
    evaluation_path = source / 'scored' / dataset / 'evaluation.json'
    evaluation = read_json(evaluation_path)
    if [(r['id'], r['text'], r['label']) for r in evaluation] != [
            (r['id'], r['text'], r['label']) for r in splits['eval']]:
        raise ValueError(f'Saved evaluation differs from source split: {generator}/{dataset}')
    train = {r['id']: (r['text'], r['label']) for r in splits['train']}
    anchors_by_seed = {}
    input_hashes = {'splits': sha256_file(data_path), 'manifest': sha256_file(manifest_path),
                    'evaluation': sha256_file(evaluation_path)}
    for seed in study['seeds']:
        path = source / 'scored' / dataset / f'seed{seed}.json'
        anchors = read_json(path)
        for anchor in anchors:
            if train.get(anchor['id']) != (anchor['text'], anchor['label']):
                raise ValueError('Anchor is not in the saved training split')
        anchors_by_seed[seed] = anchors
        input_hashes[f'seed{seed}'] = sha256_file(path)
    # Only TEXT is used from dev/eval for candidate contamination exclusions.
    del train, splits['train']
    destination = Path(study['results_dir']) / generator / dataset / 'input_provenance.json'
    record = dict(source_root=str(source), files_sha256=input_hashes)
    if destination.exists() and read_json(destination) != record:
        raise ValueError('Historical study inputs changed')
    write_json(destination, record)
    return anchors_by_seed, evaluation, splits


def make_configs(study, generator, dataset):
    historical = load_config(study['generator_configs'][generator])
    configs = {}
    for prompt, version in study['prompts'].items():
        cfg = dataset_config(historical, dataset)
        cfg.update(artifacts_dir=str(Path(study['artifacts_dir']) / generator / prompt),
                   results_dir=str(Path(study['results_dir']) / generator / prompt),
                   prompt_version=version, generation_candidates=study['generation_candidates'],
                   generation_max_rounds=study['generation_max_rounds'])
        cfg['teacher_cache_dir'] = str(Path(study['artifacts_dir']) / generator / 'teacher_cache' / dataset)
        cfg['save_student'] = False
        configs[prompt] = cfg
    return configs


def prepare_paired_pools(study, generator, dataset, seed, originals, splits, configs):
    from .generate import generate_candidates, generation_settings
    from .validate_cfe import validate_candidates
    root = Path(study['artifacts_dir']) / generator / 'paired_pools' / dataset / f'seed{seed}'
    final_path = root / 'final.json'
    anchors = originals[:study['original_count']]
    required_policy = 'strict' if generator in study['strict_generators'] else 'nominal'
    signature = fingerprint({'study': study, 'generator': generator, 'dataset': dataset,
                             'seed': seed, 'originals': originals,
                             'settings': {p: generation_settings(c) for p, c in configs.items()}})
    if final_path.exists():
        saved = read_json(final_path)
        if saved['signature'] != signature or saved['pools_sha256'] != fingerprint(saved['pools']):
            raise ValueError('Frozen candidate pool signature/checksum changed')
        return saved
    pools = {prompt: {} for prompt in study['prompts']}
    raw_pools = {prompt: {} for prompt in study['prompts']}
    needed = anchors
    attempts = {str(a['id']): 0 for a in anchors}
    history = []
    started = time.perf_counter()
    for round_index in range(study['generation_max_rounds']):
        maximum_index = (round_index + 1) * study['generation_candidates']
        for prompt, cfg in configs.items():
            # A previously sufficient anchor can become deficient after a new
            # cross-anchor duplicate is discovered. Fill any skipped blocks on
            # re-entry; cached blocks are no-ops. This preserves equal, contiguous
            # attempt indices across prompt arms even in that case.
            for block_index in range(round_index + 1):
                cfg = dict(cfg, generation_round=block_index)
                raw = generate_candidates(needed, Path(cfg['artifacts_dir']) / 'generation' / dataset, cfg)
            raw_pools[prompt].update(trim_attempts(raw, maximum_index))
            validated = validate_candidates(
                anchors, raw_pools[prompt], cfg['teacher_models'][dataset],
                Path(cfg['artifacts_dir']) / 'validated' / dataset / f'seed{seed}', cfg)
            pools[prompt] = sanitize_study_pools(validated, originals, splits)
        for anchor in needed:
            attempts[str(anchor['id'])] = maximum_index
        counts = {prompt: eligibility_counts(anchors, pool) for prompt, pool in pools.items()}
        needed = [a for a in anchors if any(counts[p][required_policy][str(a['id'])] < study['cfe_per_anchor']
                                          for p in study['prompts'])]
        history.append({'round': round_index, 'attempts_per_anchor': dict(attempts),
                        'eligibility': counts, 'deficient_anchor_ids': [a['id'] for a in needed]})
        write_json(root / 'progress.json', dict(signature=signature, history=history,
                                              updated_at=now(), stage='generation'))
        print(json.dumps({'stage': 'pool_round', 'generator': generator, 'dataset': dataset,
                          'seed': seed, 'round': round_index, 'deficient': len(needed)}), flush=True)
        if not needed:
            break
    for prompt, rows in raw_pools.items():
        actual = {aid: len(values) for aid, values in rows.items()}
        if actual != attempts:
            raise ValueError(f'Unmatched generation attempts for {prompt}: {actual} != {attempts}')
    result = {'signature': signature, 'pools_sha256': fingerprint(pools), 'pools': pools,
              'history': history, 'attempts_per_anchor': attempts,
              'required_policy': required_policy, 'created_at': now(),
              'seconds': time.perf_counter() - started, 'remaining_deficient': [a['id'] for a in needed]}
    write_json(final_path, result)
    return result


def training_records(anchors, selected, strict, total=32):
    records = copy.deepcopy(anchors)
    for candidate in selected:
        row = copy.deepcopy(candidate)
        row['label'] = int(row['teacher_prediction'] if strict else row['requested_label'])
        records.append(row)
    if len(records) != total or len({r['id'] for r in records}) != total:
        raise ValueError('Incorrect training budget or duplicate IDs')
    if len({normalize_text(r['text']) for r in records}) != total:
        raise ValueError('Duplicate training text')
    if strict:
        by_id = {str(a['id']): a for a in anchors}
        for row in records[len(anchors):]:
            if row['teacher_prediction'] == by_id[str(row['anchor_id'])]['teacher_prediction']:
                raise ValueError('Strict counterfactual did not flip the teacher')
            if row['teacher_prediction'] != row['requested_label']:
                raise ValueError('Strict counterfactual missed its target class')
    return records


def run(study, generators=None, datasets=None, seeds=None, stage='all'):
    from .global_select import select_global_candidates, SelectionNotCertified
    states = initialize(study)
    root = Path(study['results_dir'])
    terminal = {'completed', 'infeasible', 'uncertified'}
    def save_status():
        counts = {}
        for row in states.values():
            counts[row['status']] = counts.get(row['status'], 0) + 1
        write_json(root / 'status.json', {'experiment': study['experiment'], 'updated_at': now(),
                                        'planned': len(states), 'counts': counts,
                                        'runs': list(states.values())})
    save_status()
    if stage == 'plan':
        return
    for generator in generators or study['generator_configs']:
        source = Path(study['source_root']) / generator
        for dataset in datasets or study['datasets']:
            active_seeds = seeds if seeds is not None else study['seeds']
            relevant = [r for r in states.values() if r['generator'] == generator and
                        r['dataset'] == dataset and r['seed'] in active_seeds]
            if all(r['status'] in terminal for r in relevant):
                continue
            copy_cache(source / 'generation' / dataset,
                       Path(study['artifacts_dir']) / generator / 'strategy' / 'generation' / dataset)
            copy_cache(source / 'teacher_cache' / dataset,
                       Path(study['artifacts_dir']) / generator / 'teacher_cache' / dataset)
            originals_by_seed, evaluation, splits = load_dataset_inputs(study, generator, dataset)
            configs = make_configs(study, generator, dataset)
            resolved_path = root / generator / dataset / 'resolved_configs.json'
            if resolved_path.exists() and read_json(resolved_path) != configs:
                raise ValueError('Resolved experiment config changed')
            write_json(resolved_path, configs)
            for seed in active_seeds:
                cell_rows = [r for r in relevant if r['seed'] == seed]
                if all(r['status'] in terminal for r in cell_rows):
                    continue
                originals = originals_by_seed[seed]
                anchors = originals[:study['original_count']]
                print(json.dumps({'stage': 'cell_group', 'generator': generator,
                                  'dataset': dataset, 'seed': seed, 'at': now()}), flush=True)
                frozen = prepare_paired_pools(study, generator, dataset, seed, originals, splits, configs)
                if stage == 'generate':
                    continue
                for row in cell_rows:
                    if row['status'] in terminal:
                        continue
                    out = cell_path(root, row)
                    out.mkdir(parents=True, exist_ok=True)
                    strict = row['policy'] == 'strict'
                    cfg = dict(configs[row['prompt']], require_teacher_flip=strict)
                    row.update(status='running', started_at=now())
                    save_status()
                    try:
                        if (out / 'selection.json').exists() and (out / 'training.json').exists():
                            saved = read_json(out / 'selection.json')
                            records = read_json(out / 'training.json')
                            metadata = saved['metadata']
                            if (saved['training_sha256'] != fingerprint(records)
                                    or metadata['pool_signature'] != frozen['signature']
                                    or metadata['pool_sha256'] != frozen['pools_sha256']
                                    or any(metadata[k] != row[k] for k in
                                           ('generator', 'dataset', 'seed', 'prompt', 'policy', 'condition'))
                                    or records[:len(anchors)] != anchors):
                                raise ValueError('Saved training selection changed')
                            training_records(anchors, records[len(anchors):], strict, study['budget'])
                            selection = metadata['selection']
                        else:
                            selected, selection = select_global_candidates(
                                anchors, frozen['pools'][row['prompt']], row['condition'],
                                per_anchor=study['cfe_per_anchor'], require_teacher_flip=strict,
                                time_limit=study['selection_time_limit'])
                            records = training_records(anchors, selected, strict, study['budget'])
                            metadata = {k: row[k] for k in ('generator', 'dataset', 'seed', 'prompt', 'policy', 'condition')}
                            metadata.update(budget=study['budget'], real_count=len(anchors),
                                            total_count=len(records), selection=selection,
                                            pool_signature=frozen['signature'], pool_sha256=frozen['pools_sha256'],
                                            attempts_per_anchor=dict(frozen['attempts_per_anchor']))
                            # Freeze timing-containing selection metadata as well as inputs:
                            # recomputing it would change a resumed distillation signature.
                            write_json(out / 'training.json', records)
                            write_json(out / 'selection.json', {'metadata': metadata,
                                                               'training_ids': [r['id'] for r in records],
                                                               'training_sha256': fingerprint(records)})
                        if stage == 'select':
                            row.update(status='selected', selection=selection)
                        else:
                            from .distill import distill
                            fit_started = time.perf_counter()
                            metrics = distill(records, evaluation, cfg, out, metadata)
                            row.update(status='completed', accuracy=metrics['accuracy'],
                                       macro_f1=metrics['macro_f1'],
                                       wall_seconds=time.perf_counter() - fit_started,
                                       metrics_path=str(out / 'metrics.json'))
                    except InsufficientCandidates as exc:
                        row.update(status='infeasible', error=str(exc))
                        write_json(out / 'failure.json', dict(row))
                    except SelectionNotCertified as exc:
                        row.update(status='uncertified', error=str(exc))
                        write_json(out / 'failure.json', dict(row, selection_audit=exc.metadata))
                    except Exception as exc:
                        row.update(status='failed', error=str(exc), traceback=traceback.format_exc())
                        write_json(out / 'failure.json', dict(row))
                        save_status()
                        raise
                    row['finished_at'] = now()
                    save_status()
                    print(json.dumps({'stage': 'result', **{k: row[k] for k in
                          ('generator', 'dataset', 'seed', 'prompt', 'policy', 'condition', 'status')},
                          'accuracy': row.get('accuracy')}), flush=True)
    save_status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='diverse_cod/config/global_selection_600.json')
    parser.add_argument('--generators', nargs='+')
    parser.add_argument('--datasets', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--stage', choices=['plan', 'generate', 'select', 'all'], default='all')
    args = parser.parse_args()
    study = read_json(args.config)
    for field, allowed in [('generators', study['generator_configs']), ('datasets', study['datasets']),
                           ('seeds', study['seeds'])]:
        values = getattr(args, field)
        if values is not None and (not values or not set(values) <= set(allowed)):
            parser.error(f'Unknown {field}: {values}')
    if study['original_count'] * (study['cfe_per_anchor'] + 1) != study['budget']:
        parser.error('Invalid training budget')
    run(study, args.generators, args.datasets, args.seeds, args.stage)


if __name__ == '__main__':
    main()
