"""Fine-tune a DeBERTa-v3-base teacher when no compatible checkpoint exists."""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

from .evaluate import classification_metrics
from .utils import read_json, seed_all, write_json


class _Rows(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.rows, self.tokenizer, self.max_length = rows, tokenizer, max_length
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        encoded = self.tokenizer(row["text"], truncation=True, max_length=self.max_length)
        encoded["labels"] = row["label"]
        return encoded


def train_teacher(dataset, splits, config):
    """Train on prepared train and select epochs only with train-derived dev."""
    output = Path(config["teacher_models"][dataset])
    if (output / "config.json").exists():
        return output
    seed_all(42)
    base_model = config.get("teacher_base_model", "microsoft/deberta-v3-base")
    label_names = config.get('dataset_settings', {}).get(dataset, {}).get('label_names', ['negative', 'positive'])
    num_labels = len(label_names)
    revision = config.get('teacher_base_revision')
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, revision=revision, num_labels=num_labels).cuda()
    model.config.id2label = {index: name for index, name in enumerate(label_names)}
    model.config.label2id = {name: index for index, name in enumerate(label_names)}
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_batch_size = int(config.get("teacher_train_batch_size", 8))
    source_train = splits["train"]
    max_train_samples = config.get("teacher_max_train_samples")
    if max_train_samples is not None and len(source_train) > int(max_train_samples):
        indices = list(range(len(source_train)))
        random.Random(0).shuffle(indices)
        train_rows = [source_train[index] for index in indices[:int(max_train_samples)]]
    else:
        train_rows = source_train
    train = DataLoader(_Rows(train_rows, tokenizer, config["max_length"]),
                       batch_size=train_batch_size, shuffle=True, collate_fn=collator)
    dev = DataLoader(_Rows(splits["dev"], tokenizer, config["max_length"]),
                     batch_size=32, shuffle=False, collate_fn=collator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0,
                                  betas=(.9, .98), eps=1e-6)
    accumulation = int(config.get("teacher_gradient_accumulation", 4))
    epochs = int(config.get("teacher_epochs", 5))
    steps = ((len(train) + accumulation - 1) // accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps)
    best, best_state, history = -1.0, None, []
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train(); optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train):
            batch = {k: v.cuda() for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / accumulation
            loss.backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        model.eval(); labels, predictions = [], []
        with torch.inference_mode():
            for batch in dev:
                labels.extend(batch.pop("labels").tolist())
                logits = model(**{k: v.cuda() for k, v in batch.items()}).logits
                predictions.extend(logits.argmax(-1).cpu().tolist())
        metrics = classification_metrics(labels, predictions)
        history.append({"epoch": epoch + 1, **metrics})
        if metrics["accuracy"] > best:
            best = metrics["accuracy"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output); tokenizer.save_pretrained(output)
    write_json(output / "training_manifest.json", {
        "dataset": dataset, "base_model": base_model, "label_names": label_names,
        "base_model_revision": getattr(model.config, '_commit_hash', None) or revision,
        "source_train_count": len(source_train), "train_count": len(train_rows),
        "train_cap": max_train_samples, "train_cap_shuffle_seed": 0,
        "dev_count": len(splits["dev"]),
        "epochs": epochs, "batch_size": train_batch_size, "gradient_accumulation": accumulation,
        "learning_rate": 2e-5, "best_dev_accuracy": best, "history": history,
        "seconds": time.perf_counter() - started,
        "selection": "best epoch on train-derived development only; official test untouched"})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cola", "imdb", "sentiment140", "amazon", "yelp",
                                                    "ag_news", "emotion", "trec"], required=True)
    parser.add_argument("--config", default="diverse_cod/config/primary.json")
    args = parser.parse_args()
    from .data import prepare_data
    from .run_experiments import dataset_config, load_config
    config = load_config(args.config)
    cfg = dataset_config(config, args.dataset)
    splits = prepare_data(args.dataset, Path(config["artifacts_dir"]) / "data",
                          config["split_seed"], config.get("dataset_settings", {}).get(args.dataset, {}).get("dev_size", config["dev_size"]),
                          revision=config.get('dataset_revisions', {}).get(args.dataset),
                          dev_sampling=cfg.get('dev_sampling', 'proportional'))
    train_teacher(args.dataset, splits, config)


if __name__ == "__main__":
    main()
