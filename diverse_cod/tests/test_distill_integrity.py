"""Numerical checks of the research loss and cached-label alignment."""
import math

import pytest
import torch

from diverse_cod.distill import kd_loss, validate_training_records


def test_kd_loss_matches_independent_teacher_to_student_kl():
    # Probabilities chosen to make reversed KL numerically distinguishable.
    student = torch.log(torch.tensor([[.6, .4], [.3, .7]], dtype=torch.float64)).requires_grad_()
    teacher = torch.log(torch.tensor([[.9, .1], [.2, .8]], dtype=torch.float64))
    total, ce, kl = kd_loss(student, teacher, torch.tensor([0, 1]), temperature=1., kl_alpha=20.)
    expected_ce = -(math.log(.6) + math.log(.7)) / 2
    expected_kl = (.9 * math.log(.9 / .6) + .1 * math.log(.1 / .4)
                   + .2 * math.log(.2 / .3) + .8 * math.log(.8 / .7)) / 2
    assert ce.item() == pytest.approx(expected_ce)
    assert kl.item() == pytest.approx(expected_kl, abs=1e-7)
    assert total.item() == pytest.approx(expected_ce + 20 * expected_kl)
    total.backward()
    assert torch.isfinite(student.grad).all()
    assert student.grad.abs().sum() > 0
    assert teacher.grad is None


def test_temperature_squared_scaling_and_matching_logits():
    student = torch.tensor([[1.2, -.7]])
    teacher = torch.tensor([[-.3, 2.1]])
    temperature = 2.
    _, _, kl = kd_loss(student, teacher, torch.tensor([0]), temperature, 20.)
    sp = torch.softmax(student / temperature, -1).double()
    tp = torch.softmax(teacher / temperature, -1).double()
    expected = (tp * (torch.log(tp) - torch.log(sp))).sum() * temperature**2
    assert kl.item() == pytest.approx(expected.item(), abs=1e-6)
    _, _, equal_kl = kd_loss(student, student.clone(), torch.tensor([0]), temperature, 20.)
    assert abs(equal_kl.item()) < 1e-6


def test_teacher_logits_must_align_with_prediction_and_unique_example_ids():
    record = {"id": "x", "label": 0, "teacher_prediction": 1, "teacher_logits": [-1., 2.]}
    validate_training_records([record])  # real hard label may disagree with teacher
    with pytest.raises(ValueError, match="misaligned"):
        validate_training_records([{**record, "teacher_prediction": 0}])
    with pytest.raises(ValueError, match="duplicated"):
        validate_training_records([record, record])
    with pytest.raises(ValueError, match="Invalid"):
        validate_training_records([{**record, "teacher_logits": [math.nan, 1.]}])
