"""Meaningful corruption and eligibility checks for the single-output audit."""
import copy
import json
import shutil

import numpy as np
import pytest

from diverse_cod.analyze_single_study import analyze, cell_path, check_frozen, file_hash, planned_cells, summarize
from diverse_cod.utils import config_fingerprint, fingerprint, write_json


def frozen_fixture(*, teacher_wrong=False, flip=True):
    old_prediction = int(teacher_wrong)
    new_prediction = 1 - old_prediction if flip else old_prediction
    original = dict(id='original', text='The original.', label=0,
                    teacher_prediction=old_prediction,
                    teacher_logits=[float(old_prediction == i) for i in range(2)])
    text = '  "The raw generated text."\n'
    cfe = dict(id='counterfactual', anchor_id='original', text=text, raw_generation=text,
               label=1, source_label=0, target_label=1, teacher_prediction=new_prediction,
               teacher_logits=[float(new_prediction == i) for i in range(2)])
    entry = dict(anchor_id=original['id'], counterfactual_id=cfe['id'],
                 original_teacher_prediction=old_prediction, counterfactual_teacher_prediction=new_prediction,
                 teacher_flip=flip, requested_target_agreement=new_prediction == 1, source_label=0, target_label=1)
    return dict(signature='frozen_input_signature', originals=[original], counterfactuals=[cfe],
                records_sha256=fingerprint([original, cfe]), flip_audit=[entry])


def test_literal_teacher_flip_is_distinct_from_requested_target_agreement():
    frozen = frozen_fixture(teacher_wrong=True, flip=True)
    check_frozen(frozen, frozen['originals'], {'original_count': 1})
    assert frozen['flip_audit'][0]['requested_target_agreement'] is False
    assert frozen['counterfactuals'][0]['label'] != frozen['counterfactuals'][0]['teacher_prediction']


@pytest.mark.parametrize('mutation,message', [
    ('text', 'cleaned or replaced'), ('label', 'hard label'), ('flip', 'teacher-flip audit'),
])
def test_frozen_corruption_fails_even_with_updated_checksum(mutation, message):
    frozen = frozen_fixture()
    if mutation == 'text':
        frozen['counterfactuals'][0]['text'] = 'The raw generated text.'
    elif mutation == 'label':
        frozen['counterfactuals'][0]['label'] = 0
    else:
        frozen['flip_audit'][0]['teacher_flip'] = False
    frozen['records_sha256'] = fingerprint(frozen['originals'] + frozen['counterfactuals'])
    with pytest.raises(ValueError, match=message):
        check_frozen(frozen, frozen['originals'], {'original_count': 1})


def study_fixture(tmp_path, *, flip=False):
    root = tmp_path / 'results'
    source, artifacts = tmp_path / 'source_data', tmp_path / 'artifacts'
    study = dict(experiment='fixture', generator_configs={'gen': 'unused'}, datasets=['data'], seeds=[0],
                 policies=['unchecked', 'flip_checked'], original_count=1, budget=2,
                 source_root=str(source), artifacts_dir=str(artifacts))
    write_json(root / 'config.json', study)
    live = tmp_path / 'code.py'
    live.write_text('frozen experiment source\n')
    snapshot_source = root / 'source/code.py'
    snapshot_source.parent.mkdir(parents=True)
    snapshot_source.write_text(live.read_text())
    write_json(root / 'provenance.json', {'source_hashes': {'code.py': file_hash(live)}})
    frozen = frozen_fixture(flip=flip)
    original = frozen['originals']
    evaluation = [dict(id='eval0', text='eval zero', label=0, teacher_prediction=0),
                  dict(id='eval1', text='eval one', label=1, teacher_prediction=1)]
    base = source / 'gen'
    paths = {'splits': base / 'data/data/splits.json', 'manifest': base / 'data/data/manifest.json',
             'evaluation': base / 'scored/data/evaluation.json', 'seed0': base / 'scored/data/seed0.json'}
    write_json(paths['splits'], dict(train=original, dev=[], eval=evaluation))
    write_json(paths['manifest'], {'fixture': True})
    write_json(paths['evaluation'], evaluation)
    write_json(paths['seed0'], original)
    write_json(root / 'gen/data/input_provenance.json',
               dict(source_root=str(base), files_sha256={k: file_hash(p) for k, p in paths.items()}))
    config = dict(train_batch_size=1, gradient_accumulation=1, epochs=10,
                  generator_model='fixture/model', generator_revision='a' * 40)
    write_json(root / 'gen/data/resolved_config.json', config)
    from diverse_cod.generate_single import generation_settings, source_identity, build_prompt
    settings = generation_settings(config)
    settings_hash = fingerprint(settings)
    source_identity_value = source_identity(original[0])
    source_hash = fingerprint(source_identity_value)
    record = frozen['counterfactuals'][0]
    record['generation_metadata'] = dict(candidate_index=0, attempt_count=1, round=0,
                        source_label_policy='ground_truth', source_label=0, target_label=1,
                        do_sample=False, temperature=0.0, num_beams=1, num_return_sequences=1,
                        model=settings['model'], revision=settings['revision'],
                        source_sha256=source_hash, settings_sha256=settings_hash,
                        raw_response=record['text'], prompt=build_prompt(original[0], settings)[1]['content'])
    raw_cache = {source_hash: dict(source=source_identity_value, settings_sha256=settings_hash,
                                  record=record, record_sha256=fingerprint(record))}
    generation = artifacts / 'gen/generation/data' / settings_hash[:16]
    write_json(generation / 'records.json', raw_cache)
    write_json(generation / 'manifest.json', dict(settings=settings, settings_sha256=settings_hash,
               resolved_revision=settings['revision'], records_sha256=fingerprint(raw_cache)))
    frozen['records_sha256'] = fingerprint(frozen['originals'] + frozen['counterfactuals'])
    frozen['signature'] = fingerprint(dict(study=study, generator='gen', dataset='data', seed=0,
                                           originals=original, config=config))
    write_json(artifacts / 'gen/scored/data/seed0.json', frozen)
    states = planned_cells(study)
    for state in states:
        path = cell_path(root, state, study['budget'])
        if state['policy'] == 'flip_checked' and not flip:
            state.update(status='infeasible', nonflipping_anchor_ids=['original'])
            write_json(path / 'failure.json', state)
            continue
        state.update(status='completed', accuracy=1.0, macro_f1=1.0)
        records = frozen['originals'] + frozen['counterfactuals']
        metadata = {k: state[k] for k in ('generator', 'dataset', 'seed', 'policy', 'condition')}
        metadata.update(prompt='paper_single', budget=2, real_count=1, total_count=2,
                        frozen_signature=frozen['signature'], frozen_records_sha256=frozen['records_sha256'],
                        flip_count=int(flip))
        run_config = dict(config, require_teacher_flip=state['policy'] == 'flip_checked')
        signature = fingerprint({'config': config_fingerprint(run_config), 'records': records,
                                 'evaluation': [(r['id'], r['text'], r['label'], r['teacher_prediction'])
                                                for r in evaluation], 'metadata': metadata})
        ids = [r['id'] for r in records]
        write_json(path / 'training.json', records)
        write_json(path / 'selection.json', dict(metadata=metadata, training_ids=ids,
                                               training_sha256=fingerprint(records)))
        write_json(path / 'run.json', dict(metadata, config=run_config, signature=signature,
                                          training_ids=ids, optimizer_steps=20))
        write_json(path / 'metrics.json', dict(metadata, status='completed', accuracy=1.0, macro_f1=1.0,
                                              agreement=1.0, n_eval=2, optimizer_steps=20,
                                              run_signature=signature, train_seconds=1.0, eval_seconds=.1))
        np.savez_compressed(path / 'predictions.npz', ids=['eval0', 'eval1'], labels=[0, 1],
                            predictions=[0, 1], probabilities=[[.8, .2], [.1, .9]])
    from collections import Counter
    write_json(root / 'status.json', dict(planned=len(states), runs=states,
                                         counts=dict(Counter(r['status'] for r in states))))
    return root, states


def test_full_audit_keeps_infeasible_cells_and_publishes_only_verified_metrics(tmp_path):
    root, _ = study_fixture(tmp_path)
    report = analyze(root, repo=tmp_path)
    assert report['ok'] and report['complete']
    assert report['completed_verified'] == report['infeasible_verified'] == 1
    assert report['audited_original_uses'] == 1
    assert (root / 'analysis/flip_rates.csv').exists()


def test_prediction_corruption_blocks_report(tmp_path):
    root, states = study_fixture(tmp_path)
    path = cell_path(root, states[0], 2)
    np.savez_compressed(path / 'predictions.npz', ids=['eval1', 'eval0'], labels=[0, 1],
                        predictions=[0, 1], probabilities=[[.8, .2], [.1, .9]])
    report = analyze(root, repo=tmp_path)
    assert not report['ok'] and 'IDs/order' in report['errors'][0]
    assert not (root / 'analysis/summary.csv').exists()


def test_source_drift_is_detected(tmp_path):
    root, _ = study_fixture(tmp_path)
    (tmp_path / 'code.py').write_text('changed experiment\n')
    report = analyze(root, repo=tmp_path)
    assert not report['ok'] and 'live experiment source changed' in report['errors'][0]


def test_passing_policies_are_verified_as_the_same_training_experiment(tmp_path):
    root, _ = study_fixture(tmp_path, flip=True)
    report = analyze(root, repo=tmp_path)
    assert report['ok'] and report['completed_verified'] == 2
    assert report['identical_policy_pairs_verified'] == 1


def test_historical_comparisons_require_identical_evaluation_and_training_steps(tmp_path):
    root, states = study_fixture(tmp_path)
    old = tmp_path / 'results/generator_suite/gen/data/k2/seed0/kd'
    shutil.copytree(cell_path(root, states[0], 2), old)
    for name in ('metrics.json', 'run.json'):
        value = json.loads((old / name).read_text())
        value.update(real_count=2, condition='kd')
        if name == 'run.json':
            value['training_ids'] = ['original', 'second_original']
        write_json(old / name, value)
    report = analyze(root, repo=tmp_path)
    assert report['ok'] and report['control_pairs_verified'] == 1
    run = json.loads((old / 'run.json').read_text())
    run['optimizer_steps'] += 1
    write_json(old / 'run.json', run)
    report = analyze(root, repo=tmp_path)
    assert not report['ok'] and 'optimizer/budget' in report['errors'][0]
    run['optimizer_steps'] -= 1
    write_json(old / 'run.json', run)
    np.savez_compressed(old / 'predictions.npz', ids=['eval1', 'eval0'], labels=[0, 1],
                        predictions=[0, 1], probabilities=[[.8, .2], [.1, .9]])
    report = analyze(root, repo=tmp_path)
    assert not report['ok'] and 'evaluation IDs/labels differ' in report['errors'][0]


def test_summary_does_not_impute_failed_flip_accuracy():
    rows = [dict(generator='g', dataset='d', policy='flip_checked', seed=i, status='infeasible') for i in range(5)]
    rows[0].update(status='completed', accuracy=.7, macro_f1=.6)
    result = summarize(rows)[0]
    assert result['n'] == 1 and result['accuracy_mean'] == .7
    assert result['infeasible_seeds'] == [1, 2, 3, 4] and result['accuracy_ci95_low'] is None
