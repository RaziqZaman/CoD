import copy

import pytest

from diverse_cod.run_single_study import flip_audit, planned_cells, training_records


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
