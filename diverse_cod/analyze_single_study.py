"""Audit and summarize the single-output paper-prompt CoD baselines.

All metrics use fractions. Infeasible checked cells stay visible and are never
imputed. A teacher flip means a prediction change relative to the original;
agreement with the requested (opposite ground-truth) class is a separate audit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .utils import config_fingerprint, fingerprint, read_json, write_json


FIELDS = ('generator', 'dataset', 'seed', 'policy', 'condition')
GROUPS = ('generator', 'dataset', 'policy')
TERMINAL = {'completed', 'infeasible'}
REPO = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value, repo=REPO):
    path = Path(value)
    return path if path.is_absolute() else Path(repo) / path


def planned_cells(study):
    rows = [dict(generator=g, dataset=d, seed=s, policy=p, condition='cod_single')
            for g in study['generator_configs'] for d in study['datasets']
            for s in study['seeds'] for p in study['policies']]
    require(len({tuple(r[k] for k in FIELDS) for r in rows}) == len(rows),
            'duplicate cells in study configuration')
    require(set(study['policies']) == {'unchecked', 'flip_checked'}, 'unexpected policies')
    require(study['original_count'] * 2 == study['budget'], 'incorrect single-output budget')
    return rows


def cell_path(root, row, budget=32):
    return (Path(root) / row['generator'] / row['policy'] / row['dataset'] /
            f'k{budget}' / f"seed{row['seed']}" / row['condition'])


def check_frozen(frozen, originals, study):
    """Validate the realized examples independently of eligibility decisions."""
    n = study['original_count']
    anchors, cfes = frozen['originals'], frozen['counterfactuals']
    require(anchors == originals[:n], 'frozen originals differ from historical originals')
    require(len(anchors) == len(cfes) == n, 'expected one output per original')
    records = anchors + cfes
    require(len({r['id'] for r in records}) == 2 * n, 'duplicate training IDs')
    require(frozen['records_sha256'] == fingerprint(records), 'frozen records checksum mismatch')
    audit = frozen['flip_audit']
    require(len(audit) == n, 'flip audit count differs')
    for anchor, cfe, entry in zip(anchors, cfes, audit):
        require(cfe['anchor_id'] == anchor['id'], 'counterfactual owner or order differs')
        require(cfe['text'] == cfe['raw_generation'], 'generated output was cleaned or replaced')
        require(cfe['source_label'] == anchor['label'], 'source class is not the supplied true label')
        require(cfe['label'] == cfe['target_label'] == 1 - anchor['label'],
                'counterfactual hard label is not opposite the supplied true label')
        for row in (anchor, cfe):
            logits = np.asarray(row['teacher_logits'], dtype=float)
            require(logits.shape == (2,) and np.isfinite(logits).all(), 'invalid teacher logits')
            require(int(logits.argmax()) == row['teacher_prediction'], 'teacher prediction/logit mismatch')
        flip = cfe['teacher_prediction'] != anchor['teacher_prediction']
        expected = dict(anchor_id=anchor['id'], counterfactual_id=cfe['id'],
                        original_teacher_prediction=anchor['teacher_prediction'],
                        counterfactual_teacher_prediction=cfe['teacher_prediction'],
                        teacher_flip=flip,
                        requested_target_agreement=cfe['teacher_prediction'] == cfe['target_label'],
                        source_label=anchor['label'], target_label=cfe['target_label'])
        require(all(entry.get(k) == v for k, v in expected.items()), 'incorrect teacher-flip audit')
    return records


def check_completed(path, state, study, frozen, evaluation, config):
    training = read_json(path / 'training.json')
    saved = read_json(path / 'selection.json')
    metrics = read_json(path / 'metrics.json')
    run = read_json(path / 'run.json')
    metadata = saved['metadata']
    require(training == frozen['originals'] + frozen['counterfactuals'],
            'training records differ from the shared single-output generation')
    require(saved['training_sha256'] == fingerprint(training), 'training checksum mismatch')
    require(saved['training_ids'] == run['training_ids'] == [r['id'] for r in training],
            'training ID order differs')
    require(metadata['frozen_signature'] == frozen['signature'] and
            metadata['frozen_records_sha256'] == frozen['records_sha256'], 'frozen provenance differs')
    for field in FIELDS:
        require(metadata[field] == state[field], f'{field}: wrong cell identity')
    for field, value in metadata.items():
        require(metrics.get(field) == run.get(field) == value, f'{field}: metadata differs')
    require(metadata['prompt'] == 'paper_single', 'wrong prompt identity')
    require(metadata['real_count'] == study['original_count'] and
            metadata['total_count'] == metadata['budget'] == study['budget'], 'wrong training budget')
    flip_count = sum(x['teacher_flip'] for x in frozen['flip_audit'])
    require(metadata['flip_count'] == flip_count, 'incorrect flip count')
    strict = state['policy'] == 'flip_checked'
    require(not strict or flip_count == study['original_count'], 'checked fit contains a nonflip')
    expected_config = dict(config, require_teacher_flip=strict)
    require(run['config'] == expected_config, 'run config differs from frozen resolved settings')
    signature = fingerprint({'config': config_fingerprint(expected_config), 'records': training,
                             'evaluation': [(r['id'], r['text'], r['label'], r['teacher_prediction'])
                                            for r in evaluation], 'metadata': metadata})
    require(signature == run['signature'] == metrics['run_signature'], 'distillation signature differs')
    steps = math.ceil(study['budget'] / (config['train_batch_size'] * config['gradient_accumulation'])) * config['epochs']
    require(metrics['optimizer_steps'] == run['optimizer_steps'] == steps, 'optimizer budget differs')
    require(metrics['status'] == 'completed', 'metrics not complete')
    for field in ('accuracy', 'macro_f1'):
        require(state[field] == metrics[field], f'{field}: status and metrics differ')
    spec = importlib.util.spec_from_file_location('single_prediction_audit', REPO / 'scripts/verify_global_study.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check_predictions(path, evaluation, metrics)
    return metrics


def check_generation(artifacts, generator, dataset, originals, config):
    """Verify the realized cache against inputs, decoding rules and raw text."""
    from .generate_single import generation_settings, source_identity, build_prompt
    settings = generation_settings(config)
    signature = fingerprint(settings)
    base = artifacts / generator / 'generation' / dataset / signature[:16]
    manifest, cache = read_json(base / 'manifest.json'), read_json(base / 'records.json')
    require(manifest['settings'] == settings and manifest['settings_sha256'] == signature,
            'generation settings differ from resolved configuration')
    require(manifest['resolved_revision'] == settings['revision'], 'generator revision differs')
    require(manifest['records_sha256'] == fingerprint(cache), 'generation cache checksum mismatch')
    sources = {fingerprint(source_identity(a)): source_identity(a)
               for anchors in originals.values() for a in anchors[:16]}
    require(set(sources) == set(cache), 'generation cache does not cover exactly the supplied originals')
    by_anchor = {}
    for key, source in sources.items():
        entry = cache[key]
        require(entry['source'] == source and entry['settings_sha256'] == signature,
                'generation source or settings checksum differs')
        record = entry['record']
        require(entry['record_sha256'] == fingerprint(record), 'raw generation record checksum differs')
        meta = record['generation_metadata']
        expected = dict(candidate_index=0, attempt_count=1, round=0,
                        source_label_policy='ground_truth', source_label=source['label'],
                        target_label=1 - source['label'], do_sample=False, temperature=0.0,
                        num_beams=1, num_return_sequences=1, model=settings['model'],
                        revision=settings['revision'], source_sha256=key, settings_sha256=signature)
        require(all(meta.get(k) == v for k, v in expected.items()), 'not a single greedy ground-truth prompt output')
        require(record['text'] == record['raw_generation'] == meta['raw_response'], 'raw output was changed')
        require(build_prompt(source, settings)[1]['content'] in meta['prompt'], 'paper prompt content differs')
        by_anchor[source['id']] = record
    return by_anchor


def stats(values):
    values = list(values)
    n = len(values)
    result = dict(n=n, mean=mean(values) if n else None, sd=stdev(values) if n > 1 else None,
                  ci95_low=None, ci95_high=None)
    if n >= 5:
        from scipy.stats import t
        half = float(t.ppf(.975, n - 1)) * result['sd'] / math.sqrt(n)
        result.update(ci95_low=result['mean'] - half, ci95_high=result['mean'] + half)
    return result


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in GROUPS)].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        complete = [r for r in group if r['status'] == 'completed']
        out = dict(zip(GROUPS, key), planned_n=len(group), n=len(complete),
                   completed_seeds=sorted(r['seed'] for r in complete),
                   infeasible_seeds=sorted(r['seed'] for r in group if r['status'] == 'infeasible'),
                   status_counts=dict(Counter(r['status'] for r in group)), exploratory=True)
        for metric in ('accuracy', 'macro_f1'):
            out.update({f'{metric}_{k}': v for k, v in stats(r[metric] for r in complete).items() if k != 'n'})
        summary.append(out)
    return summary


def compare_controls(root, study, rows, repo=REPO):
    """Descriptive matched-seed contrasts; these do not isolate selection."""
    historical = resolve_path(study.get('historical_results', 'results/generator_suite'), repo)
    global_root = resolve_path('results/global_selection_20261204', repo)
    training_keys = ('student_model', 'student_revision', 'max_length', 'epochs',
                     'train_batch_size', 'gradient_accumulation', 'learning_rate', 'weight_decay',
                     'adam_betas', 'adam_epsilon', 'temperature', 'kl_alpha', 'max_grad_norm',
                     'eval_batch_size', 'label_names', 'teacher_models', 'teacher_revision', 'teacher_label_order')
    notes = {
        'archived_kd': 'Contextual: KD uses 32 originals; single-output CoD uses 16 originals plus 16 generated outputs.',
        'archived_cod': 'Contextual: archived CoD uses the custom strategy prompt, teacher source labels, stochastic pools and random filtered selection; this baseline uses a ground-truth paper prompt and one unfiltered greedy output.',
        'paper_global_diverse_nominal': 'Contextual: global diversity uses 8 originals plus 24 filtered selections from stochastic paper-template pools with teacher source labels; this baseline uses 16 originals plus 16 unfiltered greedy outputs with ground-truth source labels.',
        'paper_global_diverse_strict': 'Contextual: global diversity uses 8 originals plus 24 filtered stochastic selections and requires teacher flips plus target agreement; this baseline uses 16 originals plus 16 unfiltered greedy outputs and the declared literal-flip policy.',
    }
    paired, provenance = [], {}
    groups = defaultdict(list)
    for row in rows:
        if row['status'] != 'completed':
            continue
        new_path = cell_path(root, row, study['budget'])
        new_run = read_json(new_path / 'run.json')
        g, d, seed = row['generator'], row['dataset'], row['seed']
        old_base = historical / g / d / f"k{study['budget']}" / f'seed{seed}'
        candidates = {'archived_kd': old_base / 'kd', 'archived_cod': old_base / 'cod'}
        for policy in ('nominal', 'strict'):
            if policy == 'strict' and g != 'phi35_mini':
                continue
            candidates[f'paper_global_diverse_{policy}'] = (global_root / g / 'paper' / policy / d /
                                                          f"k{study['budget']}" / f'seed{seed}' / 'global_diverse')
        for control, path in candidates.items():
            if not (path / 'metrics.json').exists():
                continue
            metrics, old_run = read_json(path / 'metrics.json'), read_json(path / 'run.json')
            require(metrics['status'] == 'completed', 'historical control metrics are not complete')
            require(metrics['budget'] == row['original_count'] * 2 and
                    old_run['optimizer_steps'] == new_run['optimizer_steps'], 'control optimizer/budget differs')
            for field in training_keys:
                require(old_run['config'].get(field) == new_run['config'].get(field),
                        f'control training/scoring setting differs: {control}/{g}/{d}/{field}')
            with np.load(new_path / 'predictions.npz', allow_pickle=False) as new, \
                    np.load(path / 'predictions.npz', allow_pickle=False) as old:
                require(np.array_equal(new['ids'], old['ids']) and np.array_equal(new['labels'], old['labels']),
                        f'control evaluation IDs/labels differ: {control}/{g}/{d}/{seed}')
            actual_originals = read_json(new_path / 'training.json')[:study['original_count']]
            require(old_run['training_ids'][:min(study['original_count'], metrics['real_count'])] ==
                    [r['id'] for r in actual_originals[:metrics['real_count']]], 'control originals are not nested')
            pair = dict(generator=g, dataset=d, seed=seed, policy=row['policy'], control=control,
                        new_real_count=study['original_count'], control_real_count=metrics['real_count'],
                        evaluation_pairing='verified_ids_and_labels', contextual=True,
                        protocol_difference=notes[control])
            for metric in ('accuracy', 'macro_f1'):
                pair.update({f'new_{metric}': row[metric], f'control_{metric}': metrics[metric],
                             f'{metric}_delta': row[metric] - metrics[metric]})
            paired.append(pair)
            groups[(g, d, row['policy'], control)].append(pair)
            for name in ('metrics.json', 'run.json', 'predictions.npz'):
                filename = str(path / name)
                if filename not in provenance:
                    provenance[filename] = file_hash(filename)
    summary = []
    for key, pairs in sorted(groups.items()):
        result = dict(zip(('generator', 'dataset', 'policy', 'control'), key), n=len(pairs),
                      paired_seeds=sorted(r['seed'] for r in pairs), contextual=True, exploratory=True,
                      protocol_difference=pairs[0]['protocol_difference'])
        for metric in ('accuracy', 'macro_f1'):
            result[f'new_{metric}_mean'] = mean(r[f'new_{metric}'] for r in pairs)
            result[f'control_{metric}_mean'] = mean(r[f'control_{metric}'] for r in pairs)
            for field, value in stats(r[f'{metric}_delta'] for r in pairs).items():
                if field != 'n':
                    result[f'{metric}_delta_{field}_pp'] = value * 100 if value is not None else None
        summary.append(result)
    write_csv(Path(root) / 'analysis/paired_control_runs.csv', paired)
    write_csv(Path(root) / 'analysis/paired_control_summary.csv', summary)
    write_json(Path(root) / 'analysis/control_provenance.json', {'source_sha256': provenance,
               'interpretation': 'Descriptive matched-seed comparisons, not isolated selector effects. KD outcomes repeated across generator roots are not independent replicates.'})
    return len(paired), len(summary)


def analyze(root, *, allow_incomplete=False, repo=REPO):
    """Write an audit report even on failure, but never publish unaudited metrics."""
    root, repo = Path(root), Path(repo)
    out = root / 'analysis'
    report = dict(ok=False, complete=False, errors=[], completed_verified=0, infeasible_verified=0)
    rows, flips, input_cache, frozen_cache = [], [], {}, {}
    try:
        study, snapshot = read_json(root / 'config.json'), read_json(root / 'status.json')
        plan = planned_cells(study)
        expected = {tuple(r[k] for k in FIELDS) for r in plan}
        states = snapshot['runs']
        require(len(states) == len(expected) and {tuple(r[k] for k in FIELDS) for r in states} == expected,
                'status does not cover the planned grid exactly')
        counts = dict(Counter(r['status'] for r in states))
        require(snapshot['planned'] == len(plan) and snapshot['counts'] == counts, 'status counts differ')
        report.update(planned=len(plan), status_counts=counts,
                      complete=all(r['status'] in TERMINAL for r in states))
        require(not counts.get('failed'), 'study contains failed cells')
        require(allow_incomplete or report['complete'], 'study contains nonterminal cells')
        provenance = read_json(root / 'provenance.json')
        for name, digest in provenance['source_hashes'].items():
            require(file_hash(root / 'source' / name) == digest, f'frozen source changed: {name}')
            require(file_hash(repo / name) == digest, f'live experiment source changed: {name}')
        source = resolve_path(study['source_root'], repo)
        artifacts = resolve_path(study['artifacts_dir'], repo)
        for state in states:
            row = {k: state[k] for k in FIELDS}
            row.update(status=state['status'], error=state.get('error'))
            rows.append(row)
            if state['status'] not in TERMINAL:
                continue
            group = (state['generator'], state['dataset'])
            generator, dataset = group
            if group not in input_cache:
                saved = read_json(root / generator / dataset / 'input_provenance.json')
                src = source / generator
                require(Path(saved['source_root']).resolve() == src.resolve(), 'historical source root differs')
                paths = {'splits': src / 'data' / dataset / 'splits.json',
                         'manifest': src / 'data' / dataset / 'manifest.json',
                         'evaluation': src / 'scored' / dataset / 'evaluation.json'}
                paths.update({f'seed{s}': src / 'scored' / dataset / f'seed{s}.json' for s in study['seeds']})
                require(set(saved['files_sha256']) == set(paths), 'input provenance does not cover source files')
                for name, path in paths.items():
                    require(file_hash(path) == saved['files_sha256'][name], f'historical input changed: {path}')
                splits, evaluation = read_json(paths['splits']), read_json(paths['evaluation'])
                require([(r['id'], r['text'], r['label']) for r in evaluation] ==
                        [(r['id'], r['text'], r['label']) for r in splits['eval']], 'evaluation split differs')
                original_map = {r['id']: (r['text'], r['label']) for r in splits['train']}
                originals = {s: read_json(paths[f'seed{s}']) for s in study['seeds']}
                for anchors in originals.values():
                    require(all(original_map.get(r['id']) == (r['text'], r['label']) for r in anchors),
                            'originals differ from frozen training split')
                config = read_json(root / generator / dataset / 'resolved_config.json')
                generated = check_generation(artifacts, generator, dataset, originals, config)
                input_cache[group] = (originals, evaluation, config, generated)
            originals, evaluation, config, generated = input_cache[group]
            key = (generator, dataset, state['seed'])
            if key not in frozen_cache:
                frozen = read_json(artifacts / generator / 'scored' / dataset / f"seed{state['seed']}.json")
                check_frozen(frozen, originals[state['seed']], study)
                require(frozen['signature'] == fingerprint(dict(study=study, generator=generator,
                        dataset=dataset, seed=state['seed'], originals=originals[state['seed']][:study['original_count']],
                        config=config)), 'frozen input signature differs')
                for cfe in frozen['counterfactuals']:
                    raw = generated[str(cfe['anchor_id'])]
                    require(all(cfe.get(k) == v for k, v in raw.items()),
                            'scored output differs from the generator cache')
                frozen_cache[key] = frozen
                for entry in frozen['flip_audit']:
                    flips.append(dict(generator=generator, dataset=dataset, seed=state['seed'], **entry))
            frozen = frozen_cache[key]
            failures = [r['anchor_id'] for r in frozen['flip_audit'] if not r['teacher_flip']]
            row.update(flip_count=study['original_count'] - len(failures), original_count=study['original_count'])
            path = cell_path(root, state, study['budget'])
            if state['status'] == 'infeasible':
                require(state['policy'] == 'flip_checked' and failures, 'incorrect infeasible classification')
                require(not (path / 'metrics.json').exists(), 'infeasible cell has metrics')
                failure = read_json(path / 'failure.json')
                require(failure['nonflipping_anchor_ids'] == failures, 'nonflip failure reasons differ')
                report['infeasible_verified'] += 1
            else:
                metrics = check_completed(path, state, study, frozen, evaluation, config)
                row.update({k: metrics[k] for k in ('accuracy', 'macro_f1', 'agreement', 'n_eval',
                                                   'train_seconds', 'eval_seconds', 'optimizer_steps')})
                report['completed_verified'] += 1
        summary = summarize(rows)
        flip_groups = defaultdict(list)
        for row in flips:
            flip_groups[(row['generator'], row['dataset'])].append(row)
        rates = [dict(generator=g, dataset=d, original_uses=len(group),
                      teacher_flips=sum(r['teacher_flip'] for r in group),
                      teacher_flip_rate=mean(r['teacher_flip'] for r in group),
                      target_agreements=sum(r['requested_target_agreement'] for r in group),
                      target_agreement_rate=mean(r['requested_target_agreement'] for r in group))
                 for (g, d), group in sorted(flip_groups.items())]
        paired_policies = 0
        completed = {tuple(r[k] for k in FIELDS): r for r in rows if r['status'] == 'completed'}
        for row in rows:
            if row['policy'] != 'flip_checked' or row['status'] != 'completed':
                continue
            other = dict(row, policy='unchecked')
            require(tuple(other[k] for k in FIELDS) in completed, 'completed checked cell lacks its unchecked fit')
            with np.load(cell_path(root, row, study['budget']) / 'predictions.npz', allow_pickle=False) as checked, \
                    np.load(cell_path(root, other, study['budget']) / 'predictions.npz', allow_pickle=False) as unchecked:
                require(np.array_equal(checked['predictions'], unchecked['predictions']) and
                        np.allclose(checked['probabilities'], unchecked['probabilities'], rtol=0, atol=1e-6),
                        'identical shared-policy training produced different predictions')
            paired_policies += 1
        pairs, comparisons = compare_controls(root, study, rows, repo)
        write_csv(out / 'run_metrics.csv', rows)
        write_csv(out / 'summary.csv', summary)
        write_csv(out / 'flip_audit.csv', flips)
        write_csv(out / 'flip_rates.csv', rates)
        report.update(ok=True, summary_groups=len(summary), audited_original_uses=len(flips),
                      identical_policy_pairs_verified=paired_policies,
                      control_pairs_verified=pairs, control_comparison_groups=comparisons)
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
    write_json(out / 'final_audit.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results/paper_single_20261204')
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    report = analyze(args.results, allow_incomplete=args.allow_incomplete)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['ok'] else 1)


if __name__ == '__main__':
    main()
