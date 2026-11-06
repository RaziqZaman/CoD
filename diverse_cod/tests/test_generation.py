"""Pure QC/label tests. Fixture strings are not experimental data."""
from diverse_cod.generate import build_prompt, clean_generation, quality_failure
from diverse_cod.validate_cfe import annotate_candidate


def test_prompt_uses_teacher_prediction_not_human_label():
    anchor = {"id": "a", "text": "An odd film.", "label": 1, "teacher_prediction": 0}
    prompt = build_prompt(anchor, "lexical")[1]["content"]
    assert "from negative to positive" in prompt


def test_surface_checks_preserve_unfamiliar_but_plausible_rewrites():
    assert quality_failure("A good film.", "A dreadful film.") is None
    assert quality_failure("A good film.", " A GOOD film. ") == "unchanged"
    assert quality_failure("A good film.", "Here is a revised sentence: A bad film.") == "meta_response"
    assert quality_failure("A good film.", "1. A bad film.\n2. A dull film.") == "numbered_list"
    assert quality_failure("A good film.", "") == "empty"
    assert clean_generation('"A bad film."') == "A bad film."


def test_validity_requires_actual_teacher_flip():
    anchor = {"id": "a", "text": "A good film.", "label": 1, "teacher_prediction": 1, "teacher_probs": [.1, .9]}
    candidate = {"id": "c", "text": "A bad film.", "teacher_prediction": 0}
    result = annotate_candidate(anchor, candidate)
    assert result["valid"] and result["label"] == 0
    assert result["edit_distance"] > 0
    assert 0 < result["normalized_edit_distance"] <= 1
    candidate["teacher_prediction"] = 1
    result = annotate_candidate(anchor, candidate)
    assert not result["valid"] and result["rejection_reason"] == "teacher_nonflip"


def test_wrong_human_anchor_label_does_not_define_flip():
    anchor = {"id": "a", "text": "A good film.", "label": 0, "teacher_prediction": 1, "teacher_probs": [.1, .9]}
    result = annotate_candidate(anchor, {"id": "c", "text": "A bad film.", "teacher_prediction": 0})
    assert result["valid"] and result["label"] == 0


def test_multiclass_prompt_and_wrong_target_rejection():
    anchor = {"id": "a", "text": "Who invented radio?", "label": 3,
              "teacher_prediction": 3, "teacher_probs": [0, 0, 0, 1, 0, 0]}
    prompt = build_prompt(anchor, "entity", 4,
                          ["abbr", "entity", "description", "human", "location", "numeric"],
                          "question type classification")[1]["content"]
    assert "from human to location" in prompt
    result = annotate_candidate(anchor, {"id": "c", "text": "Where is radio city?",
                                         "requested_label": 4, "teacher_prediction": 1})
    assert not result["valid"] and result["rejection_reason"] == "wrong_target_class"
