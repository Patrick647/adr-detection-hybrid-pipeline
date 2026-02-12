#!/usr/bin/env python3
"""
Fine-tuned BERT Baseline for ADR Detection
============================================
5-fold stratified cross-validation on the 450-message ADR dataset.

Models:
  - bert-base-chinese (default)
  - hfl/chinese-roberta-wwm-ext (option)

This serves as a supervised upper-bound comparison:
  If zero-shot Hybrid-v2 (F1~0.906) approaches fine-tuned BERT,
  it demonstrates the clinical value of "zero-annotation deployment".

Usage:
  python finetune_baseline.py
  python finetune_baseline.py --model hfl/chinese-roberta-wwm-ext
  python finetune_baseline.py --epochs 5 --batch-size 16
"""

import json
import os
import sys
import time
import argparse
import warnings
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    matthews_corrcoef, confusion_matrix
)

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════

class ADRDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=max_length, return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def load_dataset():
    path = os.path.join(SCRIPT_DIR, "test_dataset_v2.json")
    if not os.path.exists(path):
        path = os.path.join(SCRIPT_DIR, "test_dataset.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    messages = data["messages"]
    texts = [m["text"] for m in messages]
    labels = [1 if m["is_adr"] else 0 for m in messages]
    difficulties = [m.get("difficulty", "unknown") for m in messages]
    ids = [m["id"] for m in messages]
    return texts, labels, difficulties, ids


# ═══════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_preds), np.array(all_labels)


def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


# ═══════════════════════════════════════════════
# Main: 5-fold CV
# ═══════════════════════════════════════════════

def run_kfold(model_name, texts, labels, difficulties, ids,
              n_folds=5, epochs=5, batch_size=16, lr=2e-5, max_length=128,
              seed=42):
    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")
    print(f"Model: {model_name}")
    print(f"Folds: {n_folds}, Epochs: {epochs}, Batch: {batch_size}, LR: {lr}")
    print()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    texts_arr = np.array(texts)
    labels_arr = np.array(labels)
    diff_arr = np.array(difficulties)
    ids_arr = np.array(ids)

    fold_metrics = []
    all_fold_preds = np.zeros(len(labels), dtype=int)
    fold_times = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts_arr, labels_arr)):
        fold_start = time.time()
        print(f"{'='*50}")
        print(f"Fold {fold+1}/{n_folds} (train={len(train_idx)}, val={len(val_idx)})")
        print(f"{'='*50}")

        # Tokenizer & model (fresh for each fold)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        ).to(device)

        # Datasets
        train_texts = texts_arr[train_idx].tolist()
        train_labels = labels_arr[train_idx].tolist()
        val_texts = texts_arr[val_idx].tolist()
        val_labels = labels_arr[val_idx].tolist()

        train_ds = ADRDataset(train_texts, train_labels, tokenizer, max_length)
        val_ds = ADRDataset(val_texts, val_labels, tokenizer, max_length)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        # Optimizer & scheduler
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )

        # Train
        best_f1 = 0
        best_preds = None
        for epoch in range(epochs):
            loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
            preds, true = evaluate(model, val_loader, device)
            m = compute_metrics(true, preds)
            print(f"  Epoch {epoch+1}/{epochs}: loss={loss:.4f} "
                  f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}")
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_preds = preds.copy()

        # Record best fold results
        best_m = compute_metrics(labels_arr[val_idx], best_preds)
        fold_metrics.append(best_m)
        all_fold_preds[val_idx] = best_preds

        fold_time = time.time() - fold_start
        fold_times.append(fold_time)
        print(f"  Best F1={best_m['f1']:.4f} (took {fold_time:.1f}s)")
        print()

        # Free memory
        del model, tokenizer, train_ds, val_ds
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Aggregate results ──
    overall = compute_metrics(labels_arr, all_fold_preds)
    mean_f1 = np.mean([m["f1"] for m in fold_metrics])
    std_f1 = np.std([m["f1"] for m in fold_metrics])

    # Stratified by difficulty
    diff_metrics = {}
    for diff in ["easy", "medium", "hard"]:
        mask = diff_arr == diff
        if mask.sum() > 0:
            diff_metrics[diff] = compute_metrics(labels_arr[mask], all_fold_preds[mask])

    return {
        "model": model_name,
        "n_folds": n_folds,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "overall": overall,
        "per_fold": fold_metrics,
        "mean_f1": round(float(mean_f1), 4),
        "std_f1": round(float(std_f1), 4),
        "by_difficulty": diff_metrics,
        "fold_times_s": [round(t, 1) for t in fold_times],
        "total_time_s": round(sum(fold_times), 1),
        "device": str(device),
        "predictions": [
            {"id": ids_arr[i], "pred": int(all_fold_preds[i]),
             "gold": int(labels_arr[i])}
            for i in range(len(labels_arr))
        ],
    }


# ═══════════════════════════════════════════════
# Report generation
# ═══════════════════════════════════════════════

def generate_report(results, output_dir):
    L = []
    L.append("# Fine-tuned BERT Baseline — 5-Fold CV Results\n")
    L.append(f"Model: `{results['model']}`  ")
    L.append(f"Device: {results['device']}  ")
    L.append(f"Config: {results['n_folds']}-fold, {results['epochs']} epochs, "
             f"batch={results['batch_size']}, lr={results['lr']}  ")
    L.append(f"Total time: {results['total_time_s']}s\n")

    # Overall
    o = results["overall"]
    L.append("## Overall Performance\n")
    L.append("| Metric | Value |")
    L.append("|:---|:---:|")
    L.append(f"| Precision | {o['precision']:.4f} |")
    L.append(f"| Recall | {o['recall']:.4f} |")
    L.append(f"| F1 | {o['f1']:.4f} |")
    L.append(f"| F1 (mean +/- std) | {results['mean_f1']:.4f} +/- {results['std_f1']:.4f} |")
    L.append(f"| Accuracy | {o['accuracy']:.4f} |")
    L.append(f"| MCC | {o['mcc']:.4f} |")
    L.append(f"| TP/FP/TN/FN | {o['tp']}/{o['fp']}/{o['tn']}/{o['fn']} |")
    L.append("")

    # Per fold
    L.append("## Per-Fold F1\n")
    L.append("| Fold | F1 | Precision | Recall | Time (s) |")
    L.append("|:---:|:---:|:---:|:---:|:---:|")
    for i, m in enumerate(results["per_fold"]):
        L.append(f"| {i+1} | {m['f1']:.4f} | {m['precision']:.4f} | "
                 f"{m['recall']:.4f} | {results['fold_times_s'][i]} |")
    L.append("")

    # By difficulty
    L.append("## By Difficulty\n")
    L.append("| Difficulty | F1 | Precision | Recall | TP | FP | TN | FN |")
    L.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for diff in ["easy", "medium", "hard"]:
        if diff in results["by_difficulty"]:
            d = results["by_difficulty"][diff]
            L.append(f"| {diff} | {d['f1']:.4f} | {d['precision']:.4f} | "
                     f"{d['recall']:.4f} | {d['tp']} | {d['fp']} | "
                     f"{d['tn']} | {d['fn']} |")
    L.append("")

    # Comparison placeholder
    L.append("## Comparison with Zero-Shot Methods\n")
    L.append("| Method | F1 | Training Data? |")
    L.append("|:---|:---:|:---:|")
    L.append(f"| Fine-tuned BERT | {o['f1']:.4f} | Yes (5-fold CV) |")
    L.append("| Hybrid-v2 (zero-shot) | 0.9062 | No |")
    L.append("| LLM-only (zero-shot) | 0.9062 | No |")
    L.append("| Rules-only | 0.5666 | No |")
    L.append("")

    report = "\n".join(L)
    path = os.path.join(output_dir, "results_bert_baseline.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report → {path}")

    json_path = os.path.join(output_dir, "results_bert_baseline.json")
    json_data = {k: v for k, v in results.items() if k != "predictions"}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"JSON → {json_path}")


def main():
    ap = argparse.ArgumentParser(description="Fine-tuned BERT Baseline (5-fold CV)")
    ap.add_argument("--model", default="bert-base-chinese",
                    help="HuggingFace model name")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=SCRIPT_DIR)
    args = ap.parse_args()

    texts, labels, difficulties, ids = load_dataset()
    print(f"Dataset: {len(texts)} messages ({sum(labels)} ADR+, "
          f"{len(labels)-sum(labels)} ADR-)")

    results = run_kfold(
        model_name=args.model,
        texts=texts, labels=labels,
        difficulties=difficulties, ids=ids,
        n_folds=args.folds, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr,
        max_length=args.max_length, seed=args.seed,
    )

    generate_report(results, args.output_dir)
    print(f"\nDone! BERT F1={results['overall']['f1']:.4f} "
          f"(mean={results['mean_f1']:.4f} +/- {results['std_f1']:.4f})")


if __name__ == "__main__":
    main()
