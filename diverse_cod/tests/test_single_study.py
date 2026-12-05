import copy
import json

import pytest

from diverse_cod.run_single_study import (
    check_archived_controls, flip_audit, initialize, planned_cells, training_records,
)


def frozen_pair(source=1, original_prediction=1, cfe_prediction=0, text=''):
    original = dict(id='original', text='Original', label=source, teacher_prediction=original_prediction)
    cfe = dict(id='cfe', anchor_id='original', text=text, raw_generation=text,
               label=1-source, source_label=source, teacher_prediction=cfe_prediction)
    return dict(originals=[original], counterfactuals=[cfe])


def test_literal_flip_is_not_target_agreement():
    # Teacher misclassified the original: the accepted flip disagrees with the
    # nominal target. The hard label must still remain opposite the supplied label.
    frozen = frozen_pair(source=1, original_prediction=0, cfe_prediction=1)
    audit = flip_audit(frozen['originals'], frozen['counterfactuals'])[0]
    assert audit['teacher_flip'] and not audit['requested_target_agreement']
    assert training_records(frozen, 'flip_checked', total=2)[1]['label'] == 0


def test_unchecked_preserves_nonflip_unchanged_and_malformed():
    for text in ('', 'Original', '"Here is a response.\n"'):
        frozen = frozen_pair(cfe_prediction=1, text=text)
        assert training_records(frozen, 'unchecked', total=2)[1]['text'] == text
        with pytest.raises(ValueError, match='infeasible'):
            training_records(frozen, 'flip_checked', total=2)


def test_training_rejects_cleaning_relabeling_wrong_owner_and_short_budget():
    frozen = frozen_pair(text=' "raw" ')
    for field, value in [('text', 'raw'), ('label', 1), ('anchor_id', 'wrong'), ('source_label', 0)]:
        corrupt = copy.deepcopy(frozen)
        corrupt['counterfactuals'][0][field] = value
        with pytest.raises(ValueError):
            training_records(corrupt, 'unchecked', total=2)
    with pytest.raises(ValueError, match='budget'):
        training_records(frozen, 'unchecked', total=32)


def test_study_grid_has_both_policies_for_all_four_generators():
    study = dict(generator_configs={str(i): '' for i in range(4)}, datasets=list('abcdef'),
                 seeds=list(range(5)), policies=['unchecked', 'flip_checked'])
    rows = planned_cells(study)
    assert len(rows) == 240
    assert sum(r['policy'] == 'flip_checked' for r in rows) == 120


def archived_reference(tmp_path, condition):
    originals = [dict(id=f'original-{i}') for i in range(32)]
    cfg = dict(student_model='frozen-student', student_revision='pinned', epochs=10)
    study = dict(historical_results=str(tmp_path))
    if condition == 'kd':
        study['historical_control_condition'] = 'kd'
    original_count = 32 if condition == 'kd' else 16
    saved = dict(condition=condition, real_count=original_count, total_count=32,
                 training_ids=[r['id'] for r in originals[:original_count]]
                 + [f'cfe-{i}' for i in range(32-original_count)], config=cfg)
    path = tmp_path / 'phi35_mini' / 'sst2' / 'k32' / 'seed5' / condition / 'run.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(saved))
    return study, originals, cfg, saved, path


@pytest.mark.parametrize('condition', ['cod', 'kd'])
def test_archived_controls_accept_original_cod_and_explicit_kd(tmp_path, condition):
    study, originals, cfg, _, _ = archived_reference(tmp_path, condition)
    # The alternative control folder is absent: KD must not require a CoD run.
    check_archived_controls(study, 'phi35_mini', 'sst2', {5: originals}, cfg)


@pytest.mark.parametrize('condition', ['cod', 'kd'])
def test_archived_controls_reject_changed_anchor_order_or_training(tmp_path, condition):
    study, originals, cfg, _, _ = archived_reference(tmp_path, condition)
    changed = copy.deepcopy(originals)
    changed[0], changed[1] = changed[1], changed[0]
    with pytest.raises(ValueError, match='Original order'):
        check_archived_controls(study, 'phi35_mini', 'sst2', {5: changed}, cfg)
    with pytest.raises(ValueError, match='training setting differs: epochs'):
        check_archived_controls(study, 'phi35_mini', 'sst2', {5: originals}, dict(cfg, epochs=11))


@pytest.mark.parametrize('field,value', [('condition', 'cod'), ('real_count', 16),
                                       ('total_count', 16), ('training_ids', ['original-0'])])
def test_kd_reference_rejects_non_kd_or_wrong_budget(tmp_path, field, value):
    study, originals, cfg, saved, path = archived_reference(tmp_path, 'kd')
    saved[field] = value
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='exactly 32 originals'):
        check_archived_controls(study, 'phi35_mini', 'sst2', {5: originals}, cfg)


def test_unknown_reference_rejected_before_reading_or_creating_files(tmp_path):
    study = dict(historical_control_condition='diverse_8', historical_results=str(tmp_path),
                 budget=32, original_count=16, policies=['unchecked', 'flip_checked'])
    with pytest.raises(ValueError, match='must be cod or kd'):
        check_archived_controls(study, 'phi35_mini', 'sst2', {}, {})
    with pytest.raises(ValueError, match='must be cod or kd'):
        initialize(study)
    assert not list(tmp_path.iterdir())
