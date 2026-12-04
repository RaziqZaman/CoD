"""Protocol and cache checks for direct single-output paper-prompt generation."""
import json

import pytest

from diverse_cod import generate_single as single


REVISION = "a" * 40


def config(**kwargs):
    return dict(generator_model="fixture/model", generator_revision=REVISION,
                generator_precision="bf16", generation_batch_size=2, **kwargs)


def test_ground_truth_source_is_independent_of_teacher_prediction():
    settings = single.generation_settings(config())
    anchor = {"id": "a", "text": "The {literal} original.", "label": 1, "teacher_prediction": 0}
    messages = single.build_prompt(anchor, settings)
    assert "Sentence: The {literal} original.\nTrue sentiment: positive\n" in messages[1]["content"]
    assert messages == single.build_prompt(dict(anchor, teacher_prediction=1), settings)
    assert single.source_identity(anchor) == single.source_identity(dict(anchor, teacher_prediction=1))
    assert settings["do_sample"] is False and settings["temperature"] == 0
    assert settings["attempts_per_original"] == 1


def test_dataset_token_limit_and_pinned_revision():
    assert single.generation_settings(config(generation_max_new_tokens=768))["max_new_tokens"] == 768
    with pytest.raises(ValueError, match="pinned"):
        single.generation_settings(dict(config(), generator_revision="main"))


def fake_models(monkeypatch, responses, fail_batch=None):
    import torch
    import transformers

    calls = {"loads": 0, "batches": [], "generate_calls": 0}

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
            calls["batches"].append(prompts)
            return Encoded(input_ids=torch.tensor([[1, 2, 3]] * len(prompts)))

        def batch_decode(self, rows, **kwargs):
            return [next(responses) for _ in rows]

    class Model:
        config = type("Config", (), {"_commit_hash": REVISION})()

        def eval(self):
            return self

        def generate(self, input_ids, **kwargs):
            calls["generate_calls"] += 1
            if calls["generate_calls"] == fail_batch:
                raise RuntimeError("Injected interruption")
            assert kwargs["do_sample"] is False
            assert kwargs["num_beams"] == kwargs["num_return_sequences"] == 1
            assert "temperature" not in kwargs and "top_p" not in kwargs
            return torch.cat([input_ids, torch.tensor([[4, 0]] * len(input_ids))], dim=1)

    def load(*args, **kwargs):
        calls["loads"] += 1
        return Model()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(transformers, "set_seed", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("reset_peak_memory_stats", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "CPU fixture")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    return calls


def test_one_raw_output_each_cross_anchor_batch_cache_and_new_source(tmp_path, monkeypatch):
    calls = fake_models(monkeypatch, iter(['  "Quoted answer."\n', "", "Malformed list: 1. one 2. two", "Replacement"]))
    anchors = [{"id": str(i), "text": f"Original {i}.", "label": i % 2,
                "teacher_prediction": 1 - i % 2} for i in range(3)]
    rows = single.generate_single(anchors, tmp_path, config())
    assert len(rows) == 3 and [len(batch) for batch in calls["batches"]] == [2, 1]
    assert rows[0]["text"] == '  "Quoted answer."\n'
    assert rows[1]["text"] == ""
    assert all(r["text"] == r["raw_generation"] == r["generation_metadata"]["raw_response"] for r in rows)
    assert [r["label"] for r in rows] == [1, 0, 1]
    assert all(r["generation_metadata"]["attempt_count"] == 1 for r in rows)
    assert single.generate_single(list(reversed(anchors)), tmp_path, config()) == list(reversed(rows))
    assert calls["loads"] == 1
    changed = dict(anchors[0], label=1)
    replacement = single.generate_single([changed], tmp_path, config())[0]
    assert calls["loads"] == 2 and replacement["label"] == 0
    assert replacement["id"] != rows[0]["id"]
    assert len(json.loads(next(tmp_path.glob("*/records.json")).read_text())) == 4


def test_corrupted_cached_output_is_rejected(tmp_path, monkeypatch):
    fake_models(monkeypatch, iter(["Generated."]))
    anchors = [{"id": "a", "text": "Original.", "label": 0}]
    single.generate_single(anchors, tmp_path, config())
    path = next(tmp_path.glob("*/records.json"))
    data = json.loads(path.read_text())
    next(iter(data.values()))["record"]["text"] = "Tampered."
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        single.generate_single(anchors, tmp_path, config())


def test_duplicate_anchor_ids_are_rejected_before_generation(tmp_path):
    anchor = {"id": "a", "text": "Original.", "label": 0}
    with pytest.raises(ValueError, match="unique"):
        single.generate_single([anchor, anchor], tmp_path, config())


def test_interrupted_generation_resumes_only_uncommitted_originals(tmp_path, monkeypatch):
    calls = fake_models(monkeypatch, iter(["First.", "Second.", "Third."]), fail_batch=2)
    anchors = [{"id": str(i), "text": f"Original {i}.", "label": i % 2} for i in range(3)]
    with pytest.raises(RuntimeError, match="Injected interruption"):
        single.generate_single(anchors, tmp_path, config())
    stored = json.loads(next(tmp_path.glob("*/records.json")).read_text())
    assert len(stored) == 2
    rows = single.generate_single(anchors, tmp_path, config())
    assert [row["text"] for row in rows] == ["First.", "Second.", "Third."]
    assert [len(batch) for batch in calls["batches"]] == [2, 1, 1]
    assert rows[:2] == [stored[single.fingerprint(single.source_identity(a))]["record"] for a in anchors[:2]]
