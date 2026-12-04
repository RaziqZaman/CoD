"""One unfiltered, greedy Appendix C.2 counterfactual per supplied original.

This is a separate protocol from the frozen repeated-sampling generator. Source
classes are the originals' supplied labels. No teacher decision, surface check,
output cleanup, candidate pool, or semantic retry occurs here.
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
import time
from pathlib import Path

from .generate import PAPER_PROMPT_SOURCE, PAPER_PROMPT_TEMPLATES, paper_prompt_family
from .utils import fingerprint, read_json, write_json


PROMPT_VERSION = "cod-paper-single-groundtruth-greedy-v1"


def generation_settings(config):
    labels = list(config.get("label_names", ["negative", "positive"]))
    task = config.get("task_description", "movie-review sentiment")
    family = paper_prompt_family(labels, task)
    revision = config["generator_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Single-output generation requires a pinned model revision")
    precision = config.get("generator_precision", "4bit")
    if precision not in {"4bit", "bf16"}:
        raise ValueError("generator_precision must be 4bit or bf16")
    settings = {
        "model": config["generator_model"], "revision": revision,
        "precision": precision, "prompt_version": PROMPT_VERSION,
        "paper_prompt_source": PAPER_PROMPT_SOURCE, "paper_prompt_family": family,
        "template_sha256": hashlib.sha256(PAPER_PROMPT_TEMPLATES[family].encode()).hexdigest(),
        "source_label_policy": "ground_truth", "target_label_policy": "opposite_ground_truth",
        "label_names": labels, "task_description": task,
        "seed": int(config.get("generation_seed", 481)),
        "batch_size": int(config.get("generation_batch_size", 4)),
        "max_new_tokens": int(config.get("generation_max_new_tokens", 128)),
        "max_input_tokens": int(config.get("generation_max_input_tokens", 2048)),
        "do_sample": False, "num_beams": 1, "num_return_sequences": 1,
        # Temperature-zero semantics are implemented by greedy decoding; an
        # actual temperature=0 argument is invalid in Transformers processors.
        "temperature": 0.0, "attempts_per_original": 1,
        "text_policy": "verbatim_decoded_response_no_cleanup",
    }
    if min(settings[k] for k in ("batch_size", "max_new_tokens", "max_input_tokens")) <= 0:
        raise ValueError("Batch size and token limits must be positive")
    return settings


def build_prompt(anchor, settings):
    label = int(anchor["label"])
    if label not in (0, 1):
        raise ValueError("Original supplied label must be binary")
    return [
        {"role": "system", "content": ""},
        {"role": "user", "content": PAPER_PROMPT_TEMPLATES[settings["paper_prompt_family"]].format(
            sentence=anchor["text"], sentiment=settings["label_names"][label])},
    ]


def source_identity(anchor):
    """Teacher predictions are intentionally not a generation input."""
    return {"id": str(anchor["id"]), "text": anchor["text"], "label": int(anchor["label"])}


def _read_records(path, settings_signature):
    records = read_json(path) if path.exists() else {}
    for key, entry in records.items():
        if (key != fingerprint(entry["source"]) or entry["settings_sha256"] != settings_signature
                or entry["record_sha256"] != fingerprint(entry["record"])):
            raise ValueError("Single-output generation cache checksum mismatch")
    return records


def generate_single(anchors, output_dir, config):
    """Return one CFE per anchor in input order, with atomic resumable caches.

    Only uncached originals are generated. Different originals share a padded
    batch, but each receives one greedy output. Each completed batch is committed
    atomically before the next batch starts. Empty or malformed decoded responses
    remain valid cache entries and are returned unchanged for downstream scoring.
    """
    settings = generation_settings(config)
    identities = [source_identity(anchor) for anchor in anchors]
    if len({source["id"] for source in identities}) != len(identities):
        raise ValueError("Input anchor IDs must be unique")
    for anchor in anchors:
        build_prompt(anchor, settings)
    settings_signature = fingerprint(settings)
    cache_dir = Path(output_dir) / settings_signature[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, records_path = cache_dir / "manifest.json", cache_dir / "records.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {
        "settings": settings, "settings_sha256": settings_signature,
    }
    if manifest["settings"] != settings or manifest["settings_sha256"] != settings_signature:
        raise ValueError("Single-output generation manifest changed")
    records = _read_records(records_path, settings_signature)
    work = [(anchor, source, fingerprint(source)) for anchor, source in zip(anchors, identities)
            if fingerprint(source) not in records]
    if not work:
        # A process can exit after its final batch commit and before updating
        # the manifest. The record checksums remain authoritative on resume.
        if records and manifest.get("records_sha256") != fingerprint(records):
            manifest["records_sha256"] = fingerprint(records)
            write_json(manifest_path, manifest)
        return [records[fingerprint(source)]["record"] for source in identities]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Local single-output generation requires CUDA")
    revision = manifest.get("resolved_revision", settings["revision"])
    if revision != settings["revision"]:
        raise ValueError("Resolved model revision differs from the pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"revision": revision, "torch_dtype": torch.bfloat16, "device_map": {"": 0}}
    if settings["precision"] == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = None
    completed = 0
    batches = (len(work) + settings["batch_size"] - 1) // settings["batch_size"]
    try:
        set_seed(settings["seed"])
        model = AutoModelForCausalLM.from_pretrained(settings["model"], **kwargs).eval()
        resolved = getattr(model.config, "_commit_hash", None) or revision
        if resolved != revision:
            raise ValueError("Loaded model revision differs from the pinned revision")
        manifest.update(resolved_revision=resolved, device=torch.cuda.get_device_name(0))
        write_json(manifest_path, manifest)
        for ordinal, start in enumerate(range(0, len(work), settings["batch_size"])):
            batch = work[start:start + settings["batch_size"]]
            prompts = [tokenizer.apply_chat_template(build_prompt(anchor, settings), tokenize=False,
                                                     add_generation_prompt=True)
                       for anchor, _, _ in batch]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                                max_length=settings["max_input_tokens"]).to("cuda")
            full_lengths = [len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
            torch.cuda.synchronize()
            batch_started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**encoded, do_sample=False, num_beams=1, num_return_sequences=1,
                                        max_new_tokens=settings["max_new_tokens"],
                                        pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - batch_started
            generated = output[:, encoded["input_ids"].shape[1]:]
            raw_texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
            if len(raw_texts) != len(batch):
                raise ValueError("Generator did not return exactly one output per original")
            for local, ((anchor, source, identity), raw) in enumerate(zip(batch, raw_texts)):
                token_ids = generated[local].tolist()
                eos = tokenizer.eos_token_id
                token_count = token_ids.index(eos) + 1 if eos in token_ids else len(token_ids)
                target = 1 - source["label"]
                row = {
                    "id": f"cfe-single-{settings_signature[:12]}-{identity[:24]}",
                    "anchor_id": source["id"], "text": raw, "raw_generation": raw,
                    "label": target, "target_label": target, "requested_label": target,
                    "source_label": source["label"], "original_label": source["label"],
                    "generation_metadata": {
                        "candidate_index": 0, "attempt_count": 1, "round": 0,
                        "strategy": "paper_single", "seed": settings["seed"],
                        "model": settings["model"], "revision": resolved,
                        "precision": settings["precision"], "prompt_version": PROMPT_VERSION,
                        "paper_prompt_source": PAPER_PROMPT_SOURCE,
                        "source_label_policy": "ground_truth", "source_label": source["label"],
                        "target_label": target, "do_sample": False, "temperature": 0.0,
                        "num_beams": 1, "num_return_sequences": 1,
                        "raw_response": raw, "prompt": prompts[local],
                        "input_tokens_before_truncation": full_lengths[local],
                        "input_truncated": full_lengths[local] > settings["max_input_tokens"],
                        "generated_tokens": token_count, "hit_token_limit": eos not in token_ids,
                        "batch_seconds": elapsed, "allocated_batch_seconds": elapsed / len(batch),
                        "batch_size": len(batch), "batch_anchor_ids": [s["id"] for _, s, _ in batch],
                        "source_sha256": identity, "settings_sha256": settings_signature,
                    },
                }
                records[identity] = {"source": source, "settings_sha256": settings_signature,
                                     "record": row, "record_sha256": fingerprint(row)}
            write_json(records_path, records)
            completed += len(batch)
            print(json.dumps({"stage": "single_generation", "batch": ordinal + 1, "batches": batches,
                              "outputs_cached": len(records), "seconds": round(elapsed, 3)}), flush=True)
        manifest.setdefault("runs", []).append({
            "seconds_including_load": time.perf_counter() - started, "outputs_generated": completed,
            "batches": batches, "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
        })
        manifest["records_sha256"] = fingerprint(records)
        write_json(manifest_path, manifest)
    except Exception as error:
        manifest.setdefault("failures", []).append({"type": type(error).__name__, "message": str(error),
                                                    "seconds": time.perf_counter() - started,
                                                    "outputs_committed": completed})
        write_json(manifest_path, manifest)
        raise
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return [records[fingerprint(source)]["record"] for source in identities]
