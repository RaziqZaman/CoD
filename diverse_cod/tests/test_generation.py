"""Pure QC/label tests. Fixture strings are not experimental data."""
import hashlib
import json
from pathlib import Path

import pytest

from diverse_cod.generate import (
    LEGACY_PROMPT_VERSION, LEGACY_STRATEGIES, PROMPT_VERSION,
    build_prompt, clean_generation, generation_settings, quality_failure,
)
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


def test_v1_templates_match_all_historical_strategies_and_both_sentiment_directions():
    prompts = []
    for prediction in (0, 1):
        anchor = {'id': 'a', 'text': 'An odd film.', 'label': 1, 'teacher_prediction': prediction}
        for strategy in LEGACY_STRATEGIES:
            prompts.append(build_prompt(anchor, strategy, prompt_version=LEGACY_PROMPT_VERSION))
    # Derived independently from STRATEGIES/build_prompt in commit 9b38edd.
    digest = hashlib.sha256(json.dumps(prompts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert digest == 'df4a8fa53b5837b69e548141612672e81b86c3b64d4df13e1f8d5406f9814ed6'


def test_primary_generation_cache_identity_matches_the_archived_v1_manifest():
    config = json.loads(Path('diverse_cod/config/primary.json').read_text())
    settings = generation_settings(config)
    assert settings['prompt_version'] == LEGACY_PROMPT_VERSION
    assert 'label_names' not in settings and 'task_description' not in settings
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert digest[:16] == '3eeb5c59f8b695a1'
    assert generation_settings({})['prompt_version'] == PROMPT_VERSION


def test_prompt_version_validation_rejects_unknown_versions_and_v1_multiclass():
    anchor = {'id': 'a', 'text': 'An odd film.', 'teacher_prediction': 0}
    with pytest.raises(ValueError, match='Unknown prompt_version'):
        build_prompt(anchor, 'lexical', prompt_version='typo')
    with pytest.raises(ValueError, match='Unknown prompt_version'):
        generation_settings({'prompt_version': 'typo'})
    with pytest.raises(ValueError, match='binary negative/positive'):
        build_prompt(anchor, 'lexical', 1, ['world', 'sports', 'business'],
                     prompt_version=LEGACY_PROMPT_VERSION)
    with pytest.raises(ValueError, match='binary negative/positive'):
        generation_settings({'prompt_version': LEGACY_PROMPT_VERSION,
                             'label_names': ['world', 'sports', 'business']})
