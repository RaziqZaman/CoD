"""Handoff invariants: isolated reruns, accurate scope, and analysis without training."""
import builtins
import json
import sys
from types import ModuleType

import pytest

from diverse_cod import run_experiments as runner


def write_config(path, content):
    path.write_text(json.dumps(content))
    return path


def test_recursive_inheritance_merges_mappings_and_replaces_lists(tmp_path):
    write_config(tmp_path / 'base.json', {'seeds': [0, 1], 'settings': {'a': 1, 'b': 2}})
    write_config(tmp_path / 'middle.json', {'extends': 'base.json', 'settings': {'a': 3}})
    path = write_config(tmp_path / 'leaf.json', {'extends': 'middle.json', 'seeds': [4]})
    assert runner.load_config(path) == {'seeds': [4], 'settings': {'a': 3, 'b': 2}}
    write_config(tmp_path / 'base.json', {'extends': 'leaf.json'})
    with pytest.raises(ValueError, match='inheritance cycle'):
        runner.load_config(path)


def test_fresh_artifacts_remap_shared_local_teachers_only(tmp_path):
    config = {'artifacts_dir': 'artifacts/generator_suite/example', 'results_dir': 'results/old',
              'teacher_models': {'imdb': 'artifacts/paper_reproduction/teachers/imdb',
                                 'sst2': 'cliang1453/deberta-v3-base-sst2'}}
    changed = runner.override_output_dirs(config, tmp_path / 'results', tmp_path / 'artifacts')
    assert changed['teacher_models']['imdb'] == str(tmp_path / 'artifacts/teachers/imdb')
    assert changed['teacher_models']['sst2'] == config['teacher_models']['sst2']
    assert config['results_dir'] == 'results/old'


def test_budget_validation_covers_the_paper_range():
    assert [runner.valid_budget(k) for k in (8, 16, 32, 64, 128, 512)] == [8, 16, 32, 64, 128, 512]
    for invalid in (0, -8, 4, 12):
        with pytest.raises(ValueError, match='multiples of eight'):
            runner.valid_budget(invalid)


def test_prepare_status_only_contains_requested_conditions_and_passes_revision(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, 'prepare_data', lambda *args, **kwargs: calls.append(kwargs) or {})
    config = {'results_dir': str(tmp_path / 'results'), 'artifacts_dir': str(tmp_path / 'artifacts'),
              'datasets': ['sst2'], 'budgets': [32], 'seeds': [0], 'split_seed': 1729,
              'dev_size': 1000, 'dataset_revisions': {'sst2': 'a' * 40},
              'conditions': ['kd', 'cod']}
    runner.run(config, stage='prepare')
    status = json.loads((tmp_path / 'results/status.json').read_text())
    assert {row['condition'] for row in status['runs']} == {'kd', 'cod'}
    assert calls[0]['revision'] == 'a' * 40
    assert calls[0]['dev_sampling'] == 'proportional'


def test_analysis_does_not_import_torch_or_rewrite_run_provenance(tmp_path, monkeypatch):
    from diverse_cod import analyze
    monkeypatch.setattr(analyze, 'analyze_results', lambda root, output, expected_seeds:
                        {'root': root, 'output': output, 'expected_seeds': expected_seeds})
    real_import = builtins.__import__

    def reject_torch(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise AssertionError('analysis must not import torch')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', reject_torch)
    for filename in ('status.json', 'config.json'):
        (tmp_path / filename).write_text('{"original":true}\n')
    result = runner.run({'results_dir': str(tmp_path), 'datasets': ['sst2'], 'budgets': [32], 'seeds': [0]}, 'analyze')
    assert result['expected_seeds'] == [0]
    for filename in ('status.json', 'config.json'):
        assert (tmp_path / filename).read_text() == '{"original":true}\n'


def test_unknown_condition_is_rejected_before_creating_outputs(tmp_path):
    with pytest.raises(ValueError, match='Unknown'):
        runner.run({'results_dir': str(tmp_path / 'new'), 'datasets': ['sst2'],
                    'budgets': [32], 'seeds': [0]}, 'prepare', ['divers_typo'])
    assert not (tmp_path / 'new').exists()


def test_explicit_imdb_generation_limit_is_respected():
    config = {'artifacts_dir': 'artifacts', 'generation_max_new_tokens': 128,
              'dataset_settings': {'imdb': {'generation_max_new_tokens': 384}}}
    assert runner.dataset_config(config, 'imdb')['generation_max_new_tokens'] == 384
    published = runner.load_config('diverse_cod/config/paper_reproduction.json')
    assert runner.dataset_config(published, 'imdb')['generation_max_new_tokens'] == 768


def test_explicit_pin_accepts_matching_historical_cache_and_rejects_other_sources(tmp_path):
    from diverse_cod import data
    folder = tmp_path / 'sst2'
    folder.mkdir()
    splits = {name: [{'id': name, 'text': name, 'label': 0}] for name in ('train', 'dev', 'eval')}
    (folder / 'splits.json').write_text(json.dumps(splits))
    manifest = {'parameters': {'schema_version': data.SCHEMA_VERSION, 'dataset': 'sst2',
                              'split_seed': 1729, 'dev_size': 1000, 'requested_revision': None,
                              'dev_sampling': 'proportional'},
                'source_revision': 'a' * 40, 'splits_sha256': data._digest(splits)}
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    assert data.prepare_data('sst2', tmp_path, revision='a' * 40) == splits
    for kwargs in ({'revision': 'b' * 40}, {'revision': 'a' * 40, 'seed': 1730},
                   {'revision': 'a' * 40, 'dev_sampling': 'balanced'}):
        with pytest.raises(ValueError, match='configuration mismatch'):
            data.prepare_data('sst2', tmp_path, **kwargs)
    del manifest['parameters']['dev_sampling']
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='configuration mismatch'):
        data.prepare_data('sst2', tmp_path, revision='a' * 40)


def test_expanding_condition_scope_regenerates_undersized_candidate_cache(tmp_path, monkeypatch):
    generate = ModuleType('diverse_cod.generate')
    validate = ModuleType('diverse_cod.validate_cfe')
    calls = []

    def candidates(anchors, output, config):
        round_index = config['generation_round']
        calls.append((len(anchors), round_index))
        count = 1 if round_index == 0 else 3
        return {anchor['id']: [
            {'id': f"{anchor['id']}-c{index}", 'text': f"rewrite {anchor['id']} {index}",
             'valid': True, 'teacher_prediction': 1, 'label': 1, 'representation': [1., float(index)]}
            for index in range(count)] for anchor in anchors}

    generate.generate_candidates = candidates
    validate.validate_candidates = lambda anchors, pools, *args: pools
    monkeypatch.setitem(sys.modules, 'diverse_cod.generate', generate)
    monkeypatch.setitem(sys.modules, 'diverse_cod.validate_cfe', validate)
    anchors = [{'id': f'a{i}', 'text': f'original {i}', 'teacher_prediction': 0,
                'representation': [0., 0.]} for i in range(32)]
    config = {'datasets': ['sst2'], 'budgets': [32], 'seeds': [0], 'conditions': ['cod'],
              'artifacts_dir': str(tmp_path), 'teacher_models': {'sst2': 'teacher'},
              'generation_max_rounds': 2}
    splits = {'dev': [], 'eval': []}
    initial = runner.generate_pools('sst2', 0, anchors, splits, config, ['cod'])
    assert len(initial) == 16 and all(len(pool) == 1 for pool in initial.values())
    expanded = runner.generate_pools('sst2', 0, anchors, splits, config, ['diverse_8'])
    assert len(expanded) == 8 and all(len(pool) == 3 for pool in expanded.values())
    assert calls == [(16, 0), (8, 0), (8, 1)]
    assert runner.generate_pools('sst2', 0, anchors, splits, config, ['diverse_8']) == expanded
    assert len(calls) == 3  # Matching scope reuses the completed pool.


def test_training_selection_honors_dataset_specific_flip_policy(tmp_path, monkeypatch):
    distill = ModuleType('diverse_cod.distill')
    observed = {}

    def train(records, evaluation, config, output, metadata):
        observed['training_policy'] = config['require_teacher_flip']
        return {'accuracy': .5}

    def build(anchors, pools, spec, seed, require_teacher_flip):
        observed['selection_policy'] = require_teacher_flip
        return [{'id': 'a'}], {}

    distill.distill = train
    monkeypatch.setitem(sys.modules, 'diverse_cod.distill', distill)
    monkeypatch.setattr(runner, 'build_condition', build)
    config = {'artifacts_dir': str(tmp_path / 'artifacts'), 'results_dir': str(tmp_path / 'results'),
              'require_teacher_flip': True,
              'dataset_settings': {'sst2': {'require_teacher_flip': False}}}
    spec = {'name': 'cod', 'original_count': 16}
    statuses = {('sst2', 32, 0, 'cod'): {'status': 'pending'}}
    runner._train_one('sst2', 32, 0, [], {}, [], spec, config, statuses, lambda: None)
    assert observed == {'selection_policy': False, 'training_policy': False}
    assert statuses[('sst2', 32, 0, 'cod')]['status'] == 'completed'
