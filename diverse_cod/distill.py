"""Modernized KD loop derived from text-classification/ted_no_trainer.py:897–935.

Preserves CE + alpha T^2 KL(teacher || student), without legacy optional LWD.
Cached teacher logits make every comparison use identical frozen teacher outputs.
"""
from __future__ import annotations
from .utils import append_jsonl, config_fingerprint, fingerprint, read_json, seed_all, write_json
import gc
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from .evaluate import classification_metrics


def kd_loss(student_logits, teacher_logits, labels, temperature=2.0, kl_alpha=20.0):
    student_logits, teacher_logits = student_logits.float(), teacher_logits.float()
    ce = F.cross_entropy(student_logits, labels)
    kl = F.kl_div(F.log_softmax(student_logits / temperature, dim=-1),
                  F.softmax(teacher_logits / temperature, dim=-1), reduction='batchmean') * temperature**2
    return ce + kl_alpha * kl, ce, kl


def validate_training_records(records):
    if not records or len({r['id'] for r in records}) != len(records):
        raise ValueError('Empty training set or duplicated training IDs')
    num_labels = len(records[0]['teacher_logits'])
    if num_labels < 2:
        raise ValueError('Teacher logits must contain at least two classes')
    for row in records:
        logits = np.asarray(row['teacher_logits'], dtype=float)
        if logits.shape != (num_labels,) or not np.isfinite(logits).all() or not 0 <= row['label'] < num_labels:
            raise ValueError(f'Invalid labels/logits for {row["id"]}')
        if int(np.argmax(logits)) != row['teacher_prediction']:
            raise ValueError('Teacher logits and prediction are misaligned')


def distill(records, evaluation, config, output_dir, metadata):
    validate_training_records(records)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    signature = fingerprint({'config': config_fingerprint(config), 'records': records,
                             'evaluation': [(r['id'], r['text'], r['label'], r['teacher_prediction']) for r in evaluation],
                             'metadata': metadata})
    if (out / 'metrics.json').exists():
        old = read_json(out / 'metrics.json')
        if old['run_signature'] != signature:
            raise ValueError(f'Completed run config/data changed: {out}; use a new result directory')
        return old
    seed = metadata['seed']
    seed_all(seed)
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    model_id = config['student_model']
    kwargs = {'revision': config.get('student_revision')} if config.get('student_revision') else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    num_labels = len(records[0]['teacher_logits'])
    label_names = config.get('label_names', [str(index) for index in range(num_labels)])
    if len(label_names) != num_labels:
        raise ValueError('label_names must match the teacher output dimension')
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=num_labels, **kwargs).cuda()
    model.config.id2label = {index: name for index, name in enumerate(label_names)}
    model.config.label2id = {name: index for index, name in enumerate(label_names)}
    enc = tokenizer([r['text'] for r in records], padding=True, truncation=True,
                    max_length=config['max_length'], return_tensors='pt')
    # Remove fixed padding per minibatch, keeping tokenization deterministic.
    labels = torch.tensor([r['label'] for r in records], dtype=torch.long)
    logits = torch.tensor([r['teacher_logits'] for r in records], dtype=torch.float32)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if 'bias' in name or 'LayerNorm.weight' in name else decay).append(p)
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': config['weight_decay']},
                                   {'params': no_decay, 'weight_decay': 0}],
                                  lr=config['learning_rate'], betas=tuple(config['adam_betas']), eps=config['adam_epsilon'])
    bs, accum = config['train_batch_size'], config['gradient_accumulation']
    updates_per_epoch = math.ceil(metadata['budget'] / (bs * accum))
    steps = updates_per_epoch * config['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps)
    start_step, previous_seconds = 0, 0.0
    checkpoint = out / 'checkpoint.pt'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if state['signature'] != signature:
            raise ValueError('Checkpoint signature mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start_step, previous_seconds = state['step'], state['train_seconds']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        del state
    write_json(out / 'run.json', dict(metadata, config=config, signature=signature,
                                     training_ids=[r['id'] for r in records], optimizer_steps=steps,
                                     source_loss='text-classification/ted_no_trainer.py:897-935'))
    torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step, steps):
        epoch, epoch_step = divmod(step, updates_per_epoch)
        rng = np.random.default_rng(seed + 100003 * (epoch + 1))
        # Controls cycle the real records to match the optimizer-update budget.
        order = []
        target = updates_per_epoch * bs * accum
        while len(order) < target:
            order.extend(rng.permutation(len(records)).tolist())
        loss_values = []
        for micro in range(accum):
            offset = (epoch_step * accum + micro) * bs
            idx = torch.tensor(order[offset:offset + bs])
            length = int(enc['attention_mask'][idx].sum(-1).max())
            batch = {k: v[idx, :length].cuda() for k, v in enc.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                predicted = model(**batch).logits
                loss, ce, kl = kd_loss(predicted, logits[idx].cuda(), labels[idx].cuda(), config['temperature'], config['kl_alpha'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite KD loss at step {step}')
            (loss / accum).backward()
            loss_values.append([loss.item(), ce.item(), kl.item()])
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm'])
        if not torch.isfinite(grad_norm):
            raise FloatingPointError('Nonfinite gradient')
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        means = np.mean(loss_values, axis=0)
        append_jsonl(out / 'train.jsonl', {'step': step + 1, 'loss': float(means[0]),
                    'ce': float(means[1]), 'kl_t2': float(means[2]), 'lr': scheduler.get_last_lr()[0]})
        if (step + 1) % config['checkpoint_steps'] == 0 or step + 1 == steps:
            torch.cuda.synchronize()
            state = {'signature': signature, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict(), 'step': step + 1,
                     'train_seconds': previous_seconds + time.perf_counter() - started,
                     'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                     'python_rng': random.getstate(), 'numpy_rng': np.random.get_state()}
            torch.save(state, out / 'checkpoint.pt.tmp')
            os.replace(out / 'checkpoint.pt.tmp', checkpoint)
            del state
        if (step + 1) % updates_per_epoch == 0:
            print(f'{metadata["dataset"]} seed={seed} {metadata["condition"]} epoch={epoch+1}/{config["epochs"]} loss={means[0]:.4f}', flush=True)
    torch.cuda.synchronize()
    train_seconds = previous_seconds + time.perf_counter() - started
    eval_started = time.perf_counter()
    model.eval()
    predictions, probabilities = [], []
    with torch.inference_mode():
        for i in range(0, len(evaluation), config['eval_batch_size']):
            rows = evaluation[i:i+config['eval_batch_size']]
            batch = tokenizer([r['text'] for r in rows], padding=True, truncation=True,
                               max_length=config['max_length'], return_tensors='pt').to('cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                probs = model(**batch).logits.float().softmax(-1)
            probabilities.extend(probs.cpu().tolist())
            predictions.extend(probs.argmax(-1).cpu().tolist())
    torch.cuda.synchronize()
    eval_seconds = time.perf_counter() - eval_started
    metrics = classification_metrics([r['label'] for r in evaluation], predictions,
                                     [r['teacher_prediction'] for r in evaluation])
    result = dict(metadata, **metrics, status='completed', run_signature=signature,
                  train_seconds=train_seconds, eval_seconds=eval_seconds,
                  peak_vram_gb=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_vram_gb=torch.cuda.max_memory_reserved()/2**30,
                  optimizer_steps=steps, student_revision=getattr(model.config, '_commit_hash', None))
    np.savez_compressed(out / 'predictions.npz', ids=[r['id'] for r in evaluation],
                        labels=[r['label'] for r in evaluation], predictions=predictions, probabilities=probabilities)
    if config.get('save_student', True):
        model.save_pretrained(out / 'student')
        tokenizer.save_pretrained(out / 'student')
    write_json(out / 'metrics.json', result)
    checkpoint.unlink(missing_ok=True)
    del model, optimizer, scheduler, enc, labels, logits
    gc.collect()
    torch.cuda.empty_cache()
    return result
