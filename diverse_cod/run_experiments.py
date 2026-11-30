"""Sequential, resumable experiment suite. No paid APIs or evaluation selection."""
from __future__ import annotations
from .utils import config_fingerprint, fingerprint, read_json, seed_all, write_json
import argparse
import copy
import gc
import json
from pathlib import Path
import traceback
from collections import Counter
import numpy as np
from .data import condition_specs, nested_anchors, normalize_text, prepare_data
from .select import InsufficientCandidates, eligible_pool, select_candidates


def _merge_config(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if key != 'extends':
            result[key] = (_merge_config(result[key], value)
                           if isinstance(value, dict) and isinstance(result.get(key), dict)
                           else copy.deepcopy(value))
    return result


def load_config(path, _parents=()):
    """Resolve relative inheritance recursively; mappings merge and lists replace."""
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError('Config inheritance cycle: ' + ' -> '.join(map(str, (*_parents, path))))
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f'Config must be a JSON object: {path}')
    parent = config.get('extends')
    if parent is None:
        return config
    if not isinstance(parent, str) or not parent:
        raise ValueError(f'extends must name a config file: {path}')
    return _merge_config(load_config(path.parent / parent, (*_parents, path)), config)


def override_output_dirs(config, results_dir=None, artifacts_dir=None):
    """Isolate a rerun, including teachers shared with another original suite."""
    config = copy.deepcopy(config)
    if results_dir is not None:
        config['results_dir'] = str(results_dir)
    if artifacts_dir is not None:
        old_root = Path(config['artifacts_dir'])
        config['artifacts_dir'] = str(artifacts_dir)
        for dataset, model in config.get('teacher_models', {}).items():
            path = Path(model)
            local = (path.is_absolute() or path.is_relative_to(old_root)
                     or path.is_relative_to(Path('artifacts')) or path.is_dir()
                     or model.startswith(('./', '../')))
            if local:
                config['teacher_models'][dataset] = str(Path(artifacts_dir) / 'teachers' / dataset)
    return config


def valid_budget(value):
    value = int(value)
    if value < 8 or value % 8:
        raise ValueError('budgets must be positive multiples of eight, at least 8')
    return value


def selected_conditions(config, conditions=None):
    for field in ('datasets', 'budgets', 'seeds'):
        values = config.get(field)
        if not isinstance(values, list) or not values or len(values) != len(set(values)):
            raise ValueError(f'{field} must be a nonempty list without duplicates')
    if any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in config['seeds']):
        raise ValueError('seeds must be nonnegative integers')
    selected = conditions if conditions is not None else config.get('conditions')
    known = {spec['name'] for budget in config['budgets'] for spec in condition_specs(valid_budget(budget))}
    if selected is not None:
        unknown = set(selected) - known
        if not selected or unknown:
            raise ValueError(f'Unknown or empty conditions: {sorted(unknown)}; available: {sorted(known)}')
    return selected


def dataset_config(config, dataset):
    cfg = copy.deepcopy(config)
    cfg.update(copy.deepcopy(cfg.get('dataset_settings', {}).get(dataset, {})))
    if dataset in cfg.get('teacher_revisions', {}):
        cfg['teacher_revision'] = cfg['teacher_revisions'][dataset]
    cfg['teacher_cache_dir'] = str(Path(cfg['artifacts_dir']) / 'teacher_cache' / dataset)
    return cfg


def score_data(dataset, splits, config):
    from .validate_cfe import TeacherScorer
    from .evaluate import classification_metrics
    seed_all(0)
    cfg = dataset_config(config, dataset)
    folder = Path(cfg['artifacts_dir']) / 'scored' / dataset
    folder.mkdir(parents=True, exist_ok=True)
    max_anchors = max(config['budgets'])
    anchors = {seed: nested_anchors(splits['train'], seed, max_anchors) for seed in config['seeds']}
    # TeacherScorer's text/revision/config cache verifies its own provenance.
    with TeacherScorer(config['teacher_models'][dataset], cfg) as scorer:
        evaluation = scorer.score(splits['eval'], include_representation=False)
        write_json(folder / 'evaluation.json', evaluation)
        for seed in anchors:
            anchors[seed] = scorer.score(anchors[seed])
            write_json(folder / f'seed{seed}.json', anchors[seed])
        teacher_metrics = classification_metrics([r['label'] for r in evaluation], [r['teacher_prediction'] for r in evaluation])
        write_json(Path(cfg['results_dir']) / dataset / 'teacher_metrics.json', dict(teacher_metrics,
                   model=cfg['teacher_models'][dataset], revision=scorer.manifest['resolved_revision'],
                   evaluation_split='official validation' if dataset == 'sst2' else 'official test',
                   teacher_checkpoint_provenance='External source-repository checkpoint; original training/selection provenance incomplete' if dataset=='sst2' else 'Locally fine-tuned on prepared train; selected on train-derived dev'))
    return anchors, evaluation


def sanitized_pools(pools, anchors, splits):
    """Use evaluation/dev TEXT hashes only to prevent contamination; never labels."""
    forbidden = {normalize_text(r['text']) for r in anchors + splits['eval'] + splits['dev']}
    owners = {}
    for aid in sorted(pools):
        for row in pools[aid]:
            if row.get('valid'):
                owners.setdefault(normalize_text(row['text']), set()).add(aid)
    result = copy.deepcopy(pools)
    for aid, rows in result.items():
        for row in rows:
            text = normalize_text(row['text'])
            if text in forbidden:
                row.update(valid=False, rejection_reason='overlap_original_dev_or_eval')
            elif len(owners.get(text, set())) > 1:
                row.update(valid=False, rejection_reason='cross_anchor_duplicate')
    return result


def generate_pools(dataset, seed, anchors, splits, config, conditions=None):
    from .generate import generate_candidates
    from .validate_cfe import validate_candidates
    conditions = selected_conditions(config, conditions)
    cfg = dataset_config(config, dataset)
    generation_dir = Path(cfg['artifacts_dir']) / 'generation' / dataset
    validation_dir = Path(cfg['artifacts_dir']) / 'validated' / dataset / f'seed{seed}'
    signature = fingerprint({'config': config_fingerprint(cfg), 'anchors': anchors,
                             'budgets': config['budgets'],
                             'conditions': sorted(conditions) if conditions is not None else None})
    final = validation_dir / 'eligible_pools.json'
    if final.exists():
        saved = read_json(final)
        if saved['signature'] == signature:
            return saved['pools']
    requirements = {}
    for budget in config['budgets']:
        for spec in condition_specs(budget):
            if conditions and spec['name'] not in conditions:
                continue
            if spec['cfe_per_anchor']:
                for a in anchors[:spec['original_count']]:
                    requirements[a['id']] = max(requirements.get(a['id'], 0), spec['cfe_per_anchor'])
    all_anchors = [a for a in anchors if a['id'] in requirements]
    needed, pools = all_anchors, {}
    for round_index in range(cfg['generation_max_rounds']):
        cfg['generation_round'] = round_index
        new = generate_candidates(needed, generation_dir, cfg)
        pools.update(new)
        validated = validate_candidates(all_anchors, pools, cfg['teacher_models'][dataset], validation_dir, cfg)
        validated = sanitized_pools(validated, anchors, splits)
        require_flip = cfg.get('require_teacher_flip', True)
        needed = [a for a in all_anchors if len(eligible_pool(
            a, validated.get(a['id'], []), require_flip)) < requirements[a['id']]]
        counts = {a['id']: {'required': requirements[a['id']], 'eligible': len(eligible_pool(
            a, validated.get(a['id'], []), require_flip))} for a in all_anchors}
        write_json(validation_dir / 'feasibility.json', {'seed': seed, 'rounds_completed': round_index+1, 'counts': counts})
        if not needed:
            break
        print(f'{dataset} seed={seed}: {len(needed)} anchors need additional candidates after round {round_index}', flush=True)
    write_json(final, {'signature': signature, 'pools': validated})
    return validated


def build_condition(anchors, pools, spec, seed, require_teacher_flip=True):
    originals = anchors[:spec['original_count']]
    records = copy.deepcopy(originals)
    metadata = []
    for index, anchor in enumerate(originals):
        if spec['cfe_per_anchor']:
            chosen, meta = select_candidates(anchor, pools.get(anchor['id'], []), spec['cfe_per_anchor'],
                                             spec['method'], seed=seed * 1009 + index,
                                             require_teacher_flip=require_teacher_flip)
            if not require_teacher_flip:
                chosen = [dict(row, label=int(row['requested_label'])) for row in chosen]
            records.extend(copy.deepcopy(chosen))
            metadata.append(meta)
    if len(records) != spec['total_count']:
        raise ValueError('Training budget does not match condition')
    if len({normalize_text(r['text']) for r in records}) != len(records):
        raise ValueError('Duplicated text in training condition')
    selection = {'per_anchor': metadata}
    fields = ['mean_pairwise_angle', 'min_pairwise_angle', 'mean_edit_distance', 'mean_normalized_edit_distance',
              'mean_teacher_confidence', 'candidate_validity_rate', 'candidate_pool_size']
    for field in fields:
        values = [m[field] for m in metadata if m.get(field) is not None]
        selection[field] = float(np.mean(values)) if values else None
    for field in ['mean_edit_distance', 'mean_normalized_edit_distance', 'mean_teacher_confidence']:
        values = [m['pool_statistics'][field] for m in metadata if m['pool_statistics'].get(field) is not None]
        selection['candidate_' + field] = float(np.mean(values)) if values else None
    return records, selection


def run(config, stage='all', conditions=None):
    conditions = selected_conditions(config, conditions)
    root = Path(config['results_dir'])
    if stage == 'analyze':
        from .analyze import analyze_results
        return analyze_results(root, root / 'analysis', expected_seeds=config['seeds'])
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / 'status.json'
    statuses = read_json(status_path) if status_path.exists() else {'runs': []}
    by_key = {(r['dataset'], r['budget'], r['seed'], r['condition']): r for r in statuses['runs']}
    for dataset in config['datasets']:
        for budget in config['budgets']:
            for seed in config['seeds']:
                for spec in condition_specs(budget):
                    if conditions and spec['name'] not in conditions:
                        continue
                    key = (dataset, budget, seed, spec['name'])
                    by_key.setdefault(key, dict(dataset=dataset,budget=budget,seed=seed,condition=spec['name'],status='pending'))
    def status_save():
        write_json(status_path, {'runs': list(by_key.values()), 'config': config,
                                'requested_conditions': conditions})
    status_save()
    write_json(root / 'config.json', config)
    for dataset in config['datasets']:
        cfg = dataset_config(config, dataset)
        splits = prepare_data(dataset, Path(config['artifacts_dir']) / 'data', seed=config['split_seed'],
                              dev_size=cfg.get('dev_size', config['dev_size']),
                              revision=config.get('dataset_revisions', {}).get(dataset),
                              dev_sampling=cfg.get('dev_sampling', 'proportional'))
        if stage == 'prepare':
            continue
        if dataset != 'sst2' and not (Path(config['teacher_models'][dataset]) / 'config.json').exists():
            from .train_teacher import train_teacher
            train_teacher(dataset, splits, dataset_config(config, dataset))
        anchors_by_seed, evaluation = score_data(dataset, splits, config)
        if stage == 'teacher':
            continue
        for seed in config['seeds']:
            anchors = anchors_by_seed[seed]
            # Vanilla KD is deliberately the first executed student experiment.
            if stage in ('kd', 'all'):
                for budget in config['budgets']:
                    if conditions and 'kd' not in conditions:
                        continue
                    spec = condition_specs(budget)[0]
                    _train_one(dataset, budget, seed, anchors, {}, evaluation, spec, config, by_key, status_save)
            if stage == 'kd':
                continue
            needs_cfe = any(spec['cfe_per_anchor'] and (not conditions or spec['name'] in conditions)
                            for budget in config['budgets'] for spec in condition_specs(budget))
            if not needs_cfe:
                pools = {}
            elif stage in ('all', 'generate'):
                pools = generate_pools(dataset, seed, anchors, splits, config, conditions)
            else:
                path = Path(config['artifacts_dir']) / 'validated' / dataset / f'seed{seed}' / 'eligible_pools.json'
                pools = read_json(path)['pools'] if path.exists() else {}
            if stage == 'generate':
                continue
            for budget in config['budgets']:
                for spec in condition_specs(budget):
                    if conditions and spec['name'] not in conditions:
                        continue
                    if stage == 'all' and spec['name'] == 'kd':
                        continue
                    if stage == 'select':
                        try:
                            records, selection = build_condition(
                                anchors, pools, spec, seed,
                                require_teacher_flip=cfg.get('require_teacher_flip', True))
                            out = root / dataset / f'k{budget}' / f'seed{seed}' / spec['name']
                            write_json(out / 'selection.json', {'records': records, 'selection': selection})
                        except InsufficientCandidates as error:
                            by_key[(dataset,budget,seed,spec['name'])].update(status='infeasible', error=str(error))
                            status_save()
                    else:
                        _train_one(dataset,budget,seed,anchors,pools,evaluation,spec,config,by_key,status_save)
    if stage in ('all', 'train'):
        from .analyze import analyze_results
        analyze_results(root, root / 'analysis', expected_seeds=config['seeds'])


def _train_one(dataset,budget,seed,anchors,pools,evaluation,spec,config,statuses,save_status):
    from .distill import distill
    cfg = dataset_config(config, dataset)
    key = (dataset,budget,seed,spec['name'])
    out = Path(config['results_dir']) / dataset / f'k{budget}' / f'seed{seed}' / spec['name']
    try:
        records, selection = build_condition(
            anchors, pools, spec, seed,
            require_teacher_flip=cfg.get('require_teacher_flip', True))
        metadata = dict(dataset=dataset,budget=budget,seed=seed,condition=spec['name'],
                        real_count=spec['original_count'],total_count=len(records),selection=selection)
        write_json(out / 'selection.json', {'training_ids': [r['id'] for r in records], 'selection': selection})
        statuses[key].update(status='running')
        save_status()
        metrics = distill(records,evaluation,cfg,out,metadata)
        statuses[key].update(status='completed',accuracy=metrics['accuracy'])
        statuses[key].pop('error',None)
    except InsufficientCandidates as error:
        statuses[key].update(status='infeasible',error=str(error))
        print(f'INFEASIBLE {key}: {error}',flush=True)
    except Exception as error:
        statuses[key].update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        print(traceback.format_exc(),flush=True)
        save_status()
        raise
    save_status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='diverse_cod/config/primary.json')
    parser.add_argument('--stage',choices=['all','prepare','teacher','kd','generate','select','train','analyze'],default='all')
    parser.add_argument('--datasets',nargs='+',choices=['sst2','cola','imdb','sentiment140','amazon','yelp',
                                                       'ag_news','emotion','trec'])
    parser.add_argument('--seeds',nargs='+',type=int)
    parser.add_argument('--budgets',nargs='+',type=valid_budget)
    parser.add_argument('--conditions',nargs='+')
    parser.add_argument('--results-dir',help='Write rerun results to a separate directory')
    parser.add_argument('--artifacts-dir',help='Use separate data, generation caches, and local teachers')
    args=parser.parse_args()
    config=load_config(args.config)
    for field in ['datasets','seeds','budgets']:
        if getattr(args,field) is not None:
            config[field]=getattr(args,field)
    config=override_output_dirs(config,args.results_dir,args.artifacts_dir)
    try:
        run(config,args.stage,args.conditions)
    except ValueError as error:
        parser.error(str(error))

if __name__=='__main__':
    main()
