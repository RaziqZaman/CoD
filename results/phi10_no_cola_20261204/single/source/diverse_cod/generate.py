"""Local, resumable counterfactual generation; no hosted model APIs.

One sampled rewrite is produced per prompt. Strategy versions cycle eight editing
instructions; the paper version repeatedly samples one fixed task prompt. The
strategy prompts are an experimental intervention, not proof of distinct edits.
All attempts (including malformed or repeated outputs) remain in JSONL caches.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path

from . import utils as _project_environment  # Initialize local cache paths before HF imports.

STRATEGIES = {
    "lexical": "Replace the smallest number of class-indicative words or short phrases.",
    "entity": "Change a named entity, actor, object, or topic cue while retaining the sentence frame.",
    "composition": "Change a contrast, qualification, or subordinate clause to support the target class.",
    "syntax": "Restructure one clause while keeping the rewrite close and natural.",
    "context": "Alter a contextual detail or scenario that determines the class.",
    "domain_phrase": "Use a different domain-specific phrase that is diagnostic of the target class.",
    "implication": "Change what the text implies, while preserving as much explicit wording as possible.",
    "minimal_phrase": "Replace one short class-bearing phrase and keep all other wording close.",
}
PROMPT_VERSION = "diverse-cod-multiclass-rewrite-v2"
LEGACY_PROMPT_VERSION = "diverse-cod-single-rewrite-v1"
PAPER_PROMPT_VERSION = "cod-paper-repeated-v1"
PAPER_PROMPT_SOURCE = "https://arxiv.org/pdf/2510.21631#page=21"
# Hamman et al., Appendix C.2 (arXiv:2510.21631v1, printed page 21).
# Wording and paragraph boundaries are transcribed from the published boxes;
# visual PDF line wraps are joined. These differ from cfx-generator/prompts.py.
# The placeholder named "sentiment" is deliberately filled with the teacher's
# prediction, as in our strategy branch, rather than the dataset's true label.
# Thus this is a prompt-wording ablation, not an exact paper reproduction when
# the teacher misclassifies an original. Generation sampling is also unchanged.
PAPER_PROMPT_TEMPLATES = {
    "sentiment": (
        "You are an AI assistant tasked with generating counterfactual explanations for sentiment analysis.\n"
        "Given a sentence and its true sentiment label, your goal is to make the minimal necessary change to flip "
        "the sentiment while preserving the structure and meaning as much as possible.\n\n"
        "For example, if the input is:\n"
        'Sentence: "I love this movie."\n'
        "True sentiment: Positive\n"
        'A suitable counterfactual explanation would be: "I dislike this movie."\n\n'
        "Now, generate a counterfactual explanation for the following sentence:\n"
        "Sentence: {sentence}\n"
        "True sentiment: {sentiment}\n"
        "Return only the counterfactual sentence, without any additional information."
    ),
    "yelp": (
        "You are an AI assistant tasked with generating counterfactual explanations for sentiment analysis of Yelp reviews.\n"
        "Given a sentence (a Yelp review) and its true sentiment label (positive or negative), your goal is to make "
        "the minimal necessary change to flip the sentiment while preserving the structure and meaning as much as possible.\n\n"
        "For example, if the input is:\n"
        'Sentence: "This restaurant is fantastic, the food was amazing!"\n'
        "True sentiment: Positive\n"
        'A suitable counterfactual explanation would be: "This restaurant is terrible, the food was awful!"\n\n'
        "Now, generate a counterfactual explanation for the following sentence:\n"
        "Sentence: {sentence}\n"
        "True sentiment: {sentiment}\n"
        "Return only the counterfactual sentence, without any additional information."
    ),
    "cola": (
        "You are an AI assistant tasked with generating counterfactual explanations for grammaticality judgment.\n"
        "Given a sentence and its true grammaticality label (Acceptable or Unacceptable), your goal is to make "
        "the minimal necessary change to flip the grammaticality while preserving the structure and meaning as much as possible.\n\n"
        "For example, if the input is:\n"
        'Sentence: "She is going to the store."\n'
        "True grammaticality: Acceptable\n"
        'A suitable counterfactual explanation would be: "She is go to the store."\n\n'
        "Now, generate a counterfactual explanation for the following sentence:\n"
        "Sentence: {sentence}\n"
        "True grammaticality: {sentiment}\n"
        "Return only the counterfactual sentence, without any additional information."
    ),
}
# Preserved verbatim from commit 9b38edd for the original primary SST-2 study.
LEGACY_STRATEGIES = {
    "lexical": "Replace the most important evaluative word or short phrase with an opposite evaluation.",
    "negation": "Change negation or its scope naturally so the overall evaluation reverses.",
    "composition": "Change a contrast, qualification, or concessive clause so the overall sentiment reverses.",
    "syntax": "Restructure a short evaluative phrase or clause while preserving the subject and topic.",
    "aspect": "Change the judgment of one salient aspect (such as acting, plot, or execution).",
    "intensity": "Use a different degree or evaluative expression that clearly reverses the overall judgment.",
    "implication": "Change an implied recommendation, expectation, or emotional response to reverse the sentiment.",
    "minimal_phrase": "Find a different short sentiment-bearing phrase to replace; keep the other wording close.",
}


def prompt_strategies(version):
    if version == LEGACY_PROMPT_VERSION:
        return LEGACY_STRATEGIES
    if version == PROMPT_VERSION:
        return STRATEGIES
    if version == PAPER_PROMPT_VERSION:
        return {"paper": ""}
    raise ValueError(f'Unknown prompt_version: {version}')


def paper_prompt_family(label_names, task_description=None):
    """Choose one of the paper's three binary-task templates, without variants."""
    labels = list(label_names)
    if labels == ["unacceptable", "acceptable"]:
        return "cola"
    if labels == ["negative", "positive"]:
        return "yelp" if "yelp" in (task_description or "").casefold() else "sentiment"
    raise ValueError("The paper prompt supports only binary sentiment or grammatical acceptability labels")


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, path)


def _atomic_jsonl(path, rows):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
    os.replace(temp, path)


def clean_generation(raw):
    """Remove only surrounding quotation marks, preserving malformed output for QC."""
    text = raw.strip()
    if len(text) >= 2 and (text[0], text[-1]) in {( '"', '"'), ('“', '”')}:
        text = text[1:-1].strip()
    return text


def quality_failure(original, candidate):
    """Conservative surface checks; these cannot establish semantic plausibility."""
    if not isinstance(candidate, str) or not candidate.strip():
        return "empty"
    normalized = lambda s: " ".join(s.casefold().split())
    if normalized(original) == normalized(candidate):
        return "unchanged"
    if not any(c.isalpha() for c in candidate):
        return "no_alphabetic_content"
    if any(ord(c) < 32 and c not in "\n\t\r" for c in candidate):
        return "control_characters"
    if len(candidate) > max(300, 2.5 * len(original)):
        return "excessive_length"
    if len(candidate) < max(2, 0.15 * len(original)):
        return "excessive_truncation"
    if any(marker in candidate for marker in ("```", "<|im_", "[INST]", "<think>")):
        return "formatting_or_model_tokens"
    if re.match(r"(?i)^(here(?:'s| is)|counterfactual(?: sentence)?\s*:|rewritten(?: sentence)?\s*:|sentiment\s*:|i (?:cannot|can't)|as an ai)", candidate):
        return "meta_response"
    if re.search(r"(?:^|\n)\s*\d+[.)]\s+", candidate):
        return "numbered_list"
    words = candidate.casefold().split()
    if len(words) >= 12 and max(words.count(w) for w in set(words)) / len(words) > .4:
        return "repetition"
    return None


def build_prompt(anchor, strategy, target_label=None, label_names=None, task_description=None,
                 prompt_version=PROMPT_VERSION):
    strategies = prompt_strategies(prompt_version)
    prediction = int(anchor["teacher_prediction"])
    label_names = list(label_names or ["negative", "positive"])
    if prompt_version == LEGACY_PROMPT_VERSION and label_names != ['negative', 'positive']:
        raise ValueError('The v1 prompt supports only binary negative/positive sentiment labels')
    if not 0 <= prediction < len(label_names):
        raise ValueError("Teacher prediction is outside label_names")
    if target_label is None:
        if len(label_names) != 2:
            raise ValueError("target_label is required for multiclass prompts")
        target_label = 1 - prediction
    if not 0 <= int(target_label) < len(label_names) or int(target_label) == prediction:
        raise ValueError("Target must be a different valid class")
    source, target = label_names[prediction], label_names[int(target_label)]
    if prompt_version == PAPER_PROMPT_VERSION:
        if strategy != "paper":
            raise ValueError("The paper prompt has one fixed strategy: paper")
        family = paper_prompt_family(label_names, task_description)
        return [
            {"role": "system", "content": ""},
            {"role": "user", "content": PAPER_PROMPT_TEMPLATES[family].format(
                sentence=anchor["text"], sentiment=source)},
        ]
    if prompt_version == LEGACY_PROMPT_VERSION:
        return [
            {"role": "system", "content": "You edit movie-review text for a sentiment research experiment. Output only one revised review, without labels, explanations, alternatives, or quotation marks."},
            {"role": "user", "content": (
                f"Rewrite the review below to change its overall sentiment from {source} to {target}. "
                "Keep the movie/topic, named entities, natural language, and as much wording as possible. "
                "Change the opinion, not the subject or factual setting. The result must clearly express "
                f"{target} sentiment. Use this editing approach: {strategies[strategy]}\n\n"
                f"Original review:\n{anchor['text']}\n\nRevised review:"
            )},
        ]
    task_description = task_description or "movie-review sentiment"
    return [
        {"role": "system", "content": f"You edit text for a {task_description} research experiment. Output only one revised text, without labels, explanations, alternatives, or quotation marks."},
        {"role": "user", "content": (
            f"Rewrite the text below so its correct class changes from {source} to {target}. "
            "Keep it natural and preserve as much wording as possible, but change enough content for "
            f"the target class to be unambiguous. Use this editing approach: {strategies[strategy]}\n\n"
            f"Original text:\n{anchor['text']}\n\nRevised text:"
        )},
    ]


def generation_settings(config):
    """Versioned generation identity, including the original v1 cache schema."""
    model_id = config.get("generator_model", "Qwen/Qwen2.5-3B-Instruct")
    precision = config.get("generator_precision", "4bit")
    if precision not in {"4bit", "bf16"}:
        raise ValueError("generator_precision must explicitly be '4bit' or 'bf16'")
    version = config.get('prompt_version', PROMPT_VERSION)
    prompt_strategies(version)  # Fail before model loading for unsupported versions.
    labels = list(config.get('label_names', ['negative', 'positive']))
    if version == LEGACY_PROMPT_VERSION and labels != ['negative', 'positive']:
        raise ValueError('The v1 prompt supports only binary negative/positive sentiment labels')
    settings = {
        "model": model_id, "revision": config.get("generator_revision", "main"),
        "precision": precision, "prompt_version": version,
        "seed": int(config.get("generation_seed", 0)),
        "batch_size": int(config.get("generation_batch_size", 4)),
        "candidates_per_round": int(config.get("generation_candidates", 32)),
        "temperature": float(config.get("generation_temperature", .9)),
        "top_p": float(config.get("generation_top_p", .95)),
        "max_new_tokens": int(config.get("generation_max_new_tokens", 128)),
        "max_input_tokens": int(config.get("generation_max_input_tokens", 2048)),
    }
    # v1 always uses the fixed movie-review task and labels. Excluding unused
    # v2 fields preserves the cache identity of the historical implementation.
    if version in {PROMPT_VERSION, PAPER_PROMPT_VERSION}:
        settings['label_names'] = labels
        settings['task_description'] = config.get('task_description', 'movie-review sentiment')
    if version == PAPER_PROMPT_VERSION:
        settings['paper_prompt_family'] = paper_prompt_family(labels, settings['task_description'])
        settings['paper_prompt_source'] = PAPER_PROMPT_SOURCE
        settings['source_label_policy'] = 'teacher_prediction'
    if settings["batch_size"] <= 0 or settings["candidates_per_round"] <= 0:
        raise ValueError("generation batch size and candidate count must be positive")
    return settings


def generate_candidates(anchors, output_dir, config):
    """Return anchor-id -> candidate attempts, caching complete batches atomically.

    `generation_round` adds another independent block of `generation_candidates`
    samples. Returned pools include all completed rounds with the same settings.
    Cache identity includes text, original teacher prediction, model and sampling
    settings. No evaluation labels or held-out examples are accepted by this API.
    """
    settings = generation_settings(config)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    model_id, precision = settings['model'], settings['precision']
    label_names = settings.get('label_names', ['negative', 'positive'])
    task_description = settings.get('task_description', 'movie-review sentiment')
    strategies_for_version = prompt_strategies(settings['prompt_version'])
    generation_round = int(config.get("generation_round", 0))
    if generation_round < 0:
        raise ValueError("generation_round must be nonnegative")
    cache_dir = root / _hash(settings)[:16]
    cache_dir.mkdir(exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"settings": settings}
    paths, pools, work = {}, {}, []
    for anchor in anchors:
        aid = str(anchor["id"])
        identity = _hash([aid, anchor["text"], anchor["teacher_prediction"]])
        paths[aid] = cache_dir / f"{identity[:24]}.jsonl"
        rows = [json.loads(line) for line in paths[aid].read_text().splitlines() if line.strip()] if paths[aid].exists() else []
        pools[aid] = rows
        done = {int(row["generation_metadata"]["candidate_index"]) for row in rows}
        first = generation_round * settings["candidates_per_round"]
        for start in range(first, first + settings["candidates_per_round"], settings["batch_size"]):
            indices = list(range(start, min(start + settings["batch_size"], first + settings["candidates_per_round"])))
            if not all(index in done for index in indices):
                # Recreate an entire batch after interruption to preserve its RNG stream.
                work.append((anchor, identity, indices))
    if not work:
        return pools
    if not torch.cuda.is_available():
        raise RuntimeError("Local CFE generation requires the requested CUDA GPU")
    revision = manifest.get("resolved_revision", settings["revision"])
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"revision": revision, "torch_dtype": torch.bfloat16, "device_map": {"": 0}}
    if precision == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = None
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
        manifest["resolved_revision"] = getattr(model.config, "_commit_hash", None) or revision
        manifest["device"] = torch.cuda.get_device_name(0)
        _atomic_json(manifest_path, manifest)
        for ordinal, (anchor, identity, indices) in enumerate(work):
            aid = str(anchor["id"])
            seed = int(_hash([settings["seed"], identity, indices[0]])[:8], 16)
            set_seed(seed)
            strategy_names = list(strategies_for_version)
            strategies = [strategy_names[index % len(strategy_names)] for index in indices]
            targets = [label for label in range(len(label_names))
                       if label != int(anchor["teacher_prediction"])]
            requested = [targets[index % len(targets)] for index in indices]
            prompts = [tokenizer.apply_chat_template(build_prompt(anchor, strategy, target, label_names, task_description,
                                                                 prompt_version=settings['prompt_version']), tokenize=False, add_generation_prompt=True)
                       for strategy, target in zip(strategies, requested)]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=settings["max_input_tokens"]).to("cuda")
            full_lengths = [len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
            torch.cuda.synchronize()
            batch_started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**encoded, do_sample=True, temperature=settings["temperature"], top_p=settings["top_p"], max_new_tokens=settings["max_new_tokens"], pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - batch_started
            generated = output[:, encoded["input_ids"].shape[1]:]
            texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
            rows = []
            for local, (index, strategy, target, raw) in enumerate(zip(indices, strategies, requested, texts)):
                text = clean_generation(raw)
                token_ids = generated[local].tolist()
                eos = tokenizer.eos_token_id
                token_count = token_ids.index(eos) + 1 if eos in token_ids else len(token_ids)
                rows.append({
                    "id": f"cfe-{identity[:16]}-{index:04d}", "anchor_id": aid, "text": text,
                    "original_label": int(anchor["label"]), "original_teacher_prediction": int(anchor["teacher_prediction"]),
                    "requested_label": target,
                    "quality_failure": quality_failure(anchor["text"], text),
                    "generation_metadata": {"candidate_index": index, "round": index // settings["candidates_per_round"], "strategy": strategy,
                        "seed": seed, "model": model_id, "revision": manifest["resolved_revision"], "precision": precision,
                        "raw_response": raw, "prompt": prompts[local], "input_tokens_before_truncation": full_lengths[local],
                        "input_truncated": full_lengths[local] > settings["max_input_tokens"], "generated_tokens": token_count,
                        "hit_token_limit": eos not in token_ids, "batch_seconds": elapsed,
                        "allocated_batch_seconds": elapsed / len(indices), "batch_size": len(indices),
                        "prompt_version": settings['prompt_version']},
                })
            existing = [r for r in pools[aid] if r["generation_metadata"]["candidate_index"] not in indices]
            pools[aid] = sorted(existing + rows, key=lambda r: r["generation_metadata"]["candidate_index"])
            _atomic_jsonl(paths[aid], pools[aid])
            print(json.dumps({"stage": "generation", "batch": ordinal + 1, "batches": len(work), "anchor": aid, "attempts_cached": len(pools[aid]), "seconds": round(elapsed, 3)}), flush=True)
        manifest.setdefault("runs", []).append({"round": generation_round, "seconds_including_load": time.perf_counter() - started, "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30, "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30, "batches": len(work)})
        _atomic_json(manifest_path, manifest)
    except Exception as error:
        manifest.setdefault("failures", []).append({"round": generation_round, "type": type(error).__name__, "message": str(error), "seconds": time.perf_counter() - started})
        _atomic_json(manifest_path, manifest)
        raise
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", required=True, help="JSON array of teacher-scored anchors")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    pools = generate_candidates(json.loads(Path(args.anchors).read_text()), args.output_dir, json.loads(Path(args.config).read_text()))
    _atomic_json(Path(args.output_dir) / "candidate_pools.json", pools)


if __name__ == "__main__":
    main()
