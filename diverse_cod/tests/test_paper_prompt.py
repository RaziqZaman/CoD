"""Paper-prompt ablation: published wording, matched label policy, and retries."""
import hashlib
import json
from pathlib import Path

import pytest

from diverse_cod import generate


def test_appendix_c2_prompt_transcriptions_are_frozen():
    # Appendix C.2, arXiv:2510.21631v1 p.21; visual PDF wraps joined.
    expected = {
        "sentiment": "5a86e0d9fad97fdbc7550e2a5e10c2b29d851fc8b23b257c8594473e147de998",
        "yelp": "35d0fef42afc148963fc33887c6c8f7d6a78d2ba1a2227b367cd1836bcf687e2",
        "cola": "a177c68dfa2a7dc842969690fd90b7b993503928db7d0d95eaf197920ef4e72a",
    }
    assert {key: hashlib.sha256(body.encode()).hexdigest()
            for key, body in generate.PAPER_PROMPT_TEMPLATES.items()} == expected


@pytest.mark.parametrize("task,labels,example,label_field", [
    ("movie-review sentiment classification", ["negative", "positive"],
     'Sentence: "I love this movie."', "True sentiment"),
    ("Yelp review sentiment classification", ["negative", "positive"],
     'Sentence: "This restaurant is fantastic, the food was amazing!"', "True sentiment"),
    ("grammatical acceptability classification", ["unacceptable", "acceptable"],
     'Sentence: "She is going to the store."', "True grammaticality"),
])
@pytest.mark.parametrize("prediction", [0, 1])
def test_paper_prompt_matches_task_and_teacher_label(task, labels, example, label_field, prediction):
    anchor = {"id": "a", "text": "The {literal} original.",
              "label": 1 - prediction, "teacher_prediction": prediction}
    messages = generate.build_prompt(anchor, "paper", label_names=labels,
                                     task_description=task,
                                     prompt_version=generate.PAPER_PROMPT_VERSION)
    assert messages[0] == {"role": "system", "content": ""}
    assert messages[1]["role"] == "user"
    body = messages[1]["content"]
    assert example in body
    assert f"Sentence: {anchor['text']}\n{label_field}: {labels[prediction]}\n" in body
    assert "counterfactual explanations" in body
    assert "Use this editing approach" not in body
    assert body.endswith("Return only the counterfactual sentence, without any additional information.")


def test_paper_generation_identity_records_source_policy_and_keeps_sampling():
    settings = generate.generation_settings({"prompt_version": generate.PAPER_PROMPT_VERSION,
                                             "generation_candidates": 16})
    assert settings["paper_prompt_family"] == "sentiment"
    assert settings["source_label_policy"] == "teacher_prediction"
    assert settings["paper_prompt_source"] == "https://arxiv.org/pdf/2510.21631#page=21"
    assert settings["temperature"] == .9 and settings["top_p"] == .95
    assert settings["candidates_per_round"] == 16
    assert generate.prompt_strategies(generate.PAPER_PROMPT_VERSION) == {"paper": ""}


def test_paper_prompt_rejects_unsupported_labels_and_strategy_variation():
    anchor = {"id": "a", "text": "The original.", "teacher_prediction": 0}
    with pytest.raises(ValueError, match="one fixed strategy"):
        generate.build_prompt(anchor, "lexical", prompt_version=generate.PAPER_PROMPT_VERSION)
    with pytest.raises(ValueError, match="binary sentiment"):
        generate.build_prompt(anchor, "paper", target_label=1, label_names=["world", "sports", "business"],
                              prompt_version=generate.PAPER_PROMPT_VERSION)
    with pytest.raises(ValueError, match="binary sentiment"):
        generate.generation_settings({"prompt_version": generate.PAPER_PROMPT_VERSION,
                                      "label_names": ["world", "sports", "business"]})


def test_historical_v2_prompts_and_cache_identity_are_unchanged():
    # Fingerprints generated from the committed pre-ablation implementation.
    config = json.loads(Path("diverse_cod/config/paper_reproduction.json").read_text())
    settings = generate.generation_settings(config)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert digest == "d7b5682044ac31530730708772220abe7309d0fc994997f92ebf4de6affa5707"
    prompts = [generate.build_prompt({"id": "a", "text": "An odd film.", "label": 1,
                                      "teacher_prediction": prediction}, strategy)
               for prediction in (0, 1) for strategy in generate.STRATEGIES]
    digest = hashlib.sha256(json.dumps(prompts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert digest == "95d34e75b20acbc591dae42e9321ea7cefddeba99ae5210e3e99e961e3498ded"


def test_paper_candidates_repeat_one_prompt_and_append_seeded_retry_blocks(tmp_path, monkeypatch):
    import torch
    import transformers

    calls = []
    seeds = []

    class Encoded(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return json.dumps(messages)

        def __call__(self, prompts, **kwargs):
            if isinstance(prompts, str):
                return {"input_ids": [1, 2, 3]}
            calls.extend(prompts)
            return Encoded(input_ids=torch.tensor([[1, 2, 3]] * len(prompts)))

        def batch_decode(self, rows, **kwargs):
            return ["A rewritten example." for _ in rows]

    class Model:
        config = type("Config", (), {"_commit_hash": "fixture-revision"})()

        def eval(self):
            return self

        def generate(self, input_ids, **kwargs):
            assert kwargs["do_sample"] is True
            assert kwargs["temperature"] == .9 and kwargs["top_p"] == .95
            return torch.cat([input_ids, torch.tensor([[4, 0]] * len(input_ids))], dim=1)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *args, **kwargs: Model())
    monkeypatch.setattr(transformers, "set_seed", seeds.append)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("reset_peak_memory_stats", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "CPU fixture")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)

    config = {"prompt_version": generate.PAPER_PROMPT_VERSION, "generator_precision": "bf16",
              "generation_candidates": 16, "generation_batch_size": 4, "generation_seed": 481}
    anchor = {"id": "a", "text": "The original.", "label": 1, "teacher_prediction": 0}
    first = generate.generate_candidates([anchor], tmp_path, config)["a"]
    assert len(first) == 16
    retried = generate.generate_candidates([anchor], tmp_path, dict(config, generation_round=1))["a"]
    assert len(retried) == 32 and retried[:16] == first
    assert len(calls) == 32 and len(set(calls)) == 1
    metadata = [row["generation_metadata"] for row in retried]
    assert {m["strategy"] for m in metadata} == {"paper"}
    assert [m["candidate_index"] for m in metadata] == list(range(32))
    assert [m["round"] for m in metadata] == [0] * 16 + [1] * 16
    assert all(row["requested_label"] == 1 for row in retried)
    identity = generate._hash([anchor["id"], anchor["text"], anchor["teacher_prediction"]])
    assert seeds == [int(generate._hash([481, identity, start])[:8], 16) for start in range(0, 32, 4)]
    assert generate.generate_candidates([anchor], tmp_path, dict(config, generation_round=1))["a"] == retried
    assert len(calls) == 32
