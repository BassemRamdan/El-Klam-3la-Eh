"""Reproducible fine-tuning trainer and subword study for Model 2 (Separate XLM-R LID & Sentiment)."""

import argparse
import csv
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.data.loaders import SENTIMENT_IDS, read_jsonl
from src.models.multitask.collator import MultitaskCollator, MultitaskRawDataset


def compute_sent_class_weights(jsonl_path: str, power: float = 0.5) -> List[float]:
    """Compute smoothed inverse-frequency weights from training sentiment distribution."""
    counts = [0, 0, 0]
    for row in read_jsonl(jsonl_path):
        s = row.get("sentiment")
        if s in SENTIMENT_IDS:
            counts[SENTIMENT_IDS[s]] += 1
    total = sum(counts)
    raw = [(total / (3.0 * max(1, c))) ** power for c in counts]
    mean_w = sum(raw) / 3.0
    return [round(w / mean_w, 4) for w in raw]
from src.models.pretrained import (
    HFSentimentClassifier,
    HFTokenTagger,
    analyze_subword_splitting,
    load_hf_tokenizer,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_model(model: torch.nn.Module, loader: DataLoader, task: str, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss, batches = 0.0, 0
    ys, ps = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["lid_labels" if task == "lid" else "sentiment_labels"].to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        if out["loss"] is not None:
            total_loss += float(out["loss"].item())
        batches += 1
        preds = out["logits"].argmax(dim=-1)
        valid = labels.ne(-100)
        if valid.any():
            ys.extend(labels[valid].cpu().tolist())
            ps.extend(preds[valid].cpu().tolist())

    return {
        "loss": total_loss / max(1, batches),
        "accuracy": float(accuracy_score(ys, ps)) if ys else 0.0,
        "macro_f1": float(f1_score(ys, ps, average="macro", labels=[0, 1, 2], zero_division=0)) if ys else 0.0,
    }


def run_subword_study(cfg: Dict[str, Any], out_dir: Path) -> None:
    """Compare Arabic script vs. Franco/English subword splitting across XLM-R and optional mBERT."""
    records = read_jsonl(cfg["paths"]["lid_val"])[:250] + read_jsonl(cfg["paths"]["lid_franco_test"])[:250]
    rows: List[dict] = []
    backbones = [cfg["backbone"]]
    if cfg.get("compare_backbone"):
        backbones.append(cfg["compare_backbone"])

    for bb in backbones:
        try:
            tok = load_hf_tokenizer(bb)
            for r in analyze_subword_splitting(tok, records, max_records=500):
                rows.append({"backbone": bb, **r})
        except Exception as exc:
            print(f"[WARN] Subword study skipped for {bb}: {exc}")

    if rows:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "tokenization_stats.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"[HF Subword Study] Wrote {len(rows)} rows to {out_dir / 'tokenization_stats.csv'}")


def _configure_memory_options(encoder: torch.nn.Module, tr: Dict[str, Any]) -> None:
    """Optionally freeze lower encoder layers/embeddings and enable gradient checkpointing for 8GB GPUs."""
    use_gc = bool(tr.get("gradient_checkpointing", False)) and hasattr(encoder, "gradient_checkpointing_enable")
    if use_gc:
        encoder.gradient_checkpointing_enable()
    freeze_emb = bool(tr.get("freeze_embeddings", False))
    if freeze_emb and hasattr(encoder, "embeddings"):
        for p in encoder.embeddings.parameters():
            p.requires_grad = False
        if use_gc and hasattr(encoder, "enable_input_require_grads"):
            encoder.enable_input_require_grads()
    n_freeze = int(tr.get("freeze_bottom_layers", 0))
    if n_freeze > 0 and hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
        for layer in encoder.encoder.layer[:n_freeze]:
            for p in layer.parameters():
                p.requires_grad = False


def train_single_task(cfg: Dict[str, Any], task: str, tiny_model: bool = False) -> Dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = cfg["training"]
    mc = cfg["model"]
    paths = cfg["paths"]
    backbone = cfg.get("backbone", "xlm-roberta-base")
    tokenizer = load_hf_tokenizer(backbone)
    collator = MultitaskCollator(tokenizer, max_length=int(mc.get("max_length", 128)))

    bs = int(tr["batch_size"])
    epochs = int(tr["epochs"])
    view = tr.get("text_view", "normalized")

    clean_sent = bool(mc.get("clean_sentiment_tokens", False)) and task == "sent"
    train_path = paths["lid_train"] if task == "lid" else paths["sent_train"]
    val_path = paths["lid_val"] if task == "lid" else paths["sent_val"]
    train_loader = DataLoader(MultitaskRawDataset(train_path, task=task, text_view=view, clean_sentiment_tokens=clean_sent), batch_size=bs, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(MultitaskRawDataset(val_path, task=task, text_view=view, clean_sentiment_tokens=clean_sent), batch_size=bs, shuffle=False, collate_fn=collator)

    cfg_override = None
    if tiny_model:
        from transformers import XLMRobertaConfig
        cfg_override = XLMRobertaConfig(vocab_size=tokenizer.vocab_size, hidden_size=128, num_hidden_layers=1, num_attention_heads=4, intermediate_size=256, max_position_embeddings=514)

    if task == "lid":
        model = HFTokenTagger(backbone=backbone, dropout=float(mc.get("lid_dropout", 0.1)), pretrained=not tiny_model, config_override=cfg_override).to(device)
        ckpt_dir = Path(paths["lid_checkpoint_dir"])
        _configure_memory_options(model.encoder, tr)
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": float(tr["learning_rate"])}]
    else:
        class_weights = (
            compute_sent_class_weights(train_path, power=float(tr.get("class_weight_power", 0.5)))
            if bool(tr.get("use_class_weights", False))
            else None
        )
        model = HFSentimentClassifier(
            backbone=backbone,
            dropout=float(mc.get("sent_dropout", 0.2)),
            pooling=str(mc.get("pooling", "mean")),
            class_weights=class_weights,
            label_smoothing=float(mc.get("label_smoothing", 0.0)),
            clean_sentiment_tokens=clean_sent,
            pretrained=not tiny_model,
            config_override=cfg_override,
        ).to(device)
        ckpt_dir = Path(paths["sent_checkpoint_dir"])
        _configure_memory_options(model.encoder, tr)
        param_groups = [
            {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": float(tr["learning_rate"])},
            {"params": [p for p in model.classifier.parameters() if p.requires_grad], "lr": float(tr.get("head_learning_rate", tr["learning_rate"]))},
        ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(tr.get("weight_decay", 0.01)))
    grad_accum = max(1, int(tr.get("gradient_accumulation_steps", 1)))
    total_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup = max(1, int(total_steps * float(tr.get("warmup_ratio", 0.1))))
    if tr.get("lr_schedule", "linear") == "cosine":
        def _lr_fn(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_fn)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: float(step + 1) / float(warmup) if step < warmup else max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup))),
        )

    use_amp = bool(tr.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(paths["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_f1, best_epoch, stale = -1.0, 0, 0
    history: List[dict] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running, steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["lid_labels" if task == "lid" else "sentiment_labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out["loss"]
                scaled_loss = loss / grad_accum
            scaler.scale(scaled_loss).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr.get("gradient_clip", 1.0)))
                old_scale = scaler.get_scale() if use_amp else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (not use_amp) or (scaler.get_scale() >= old_scale):
                    scheduler.step()
            running += float(loss.item())
            steps += 1

        val_m = evaluate_model(model, val_loader, task, device)
        row = {
            "epoch": epoch,
            "train_loss": round(running / max(1, steps), 5),
            "val_loss": round(val_m["loss"], 5),
            "val_accuracy": round(val_m["accuracy"], 5),
            "val_macro_f1": round(val_m["macro_f1"], 5),
        }
        history.append(row)
        print(f"[HF-{task.upper()}] Epoch {epoch}/{epochs}: {row}", flush=True)

        if val_m["macro_f1"] > best_f1 + float(tr.get("min_delta", 0.0005)):
            best_f1 = val_m["macro_f1"]
            best_epoch = epoch
            stale = 0
            model.save_checkpoint(ckpt_dir, extra_metadata={"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "text_view": view})
            tokenizer.save_pretrained(ckpt_dir)
            with (ckpt_dir / "hf_config.yaml").open("w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
        else:
            stale += 1
            if stale >= int(tr.get("patience", 2)):
                print(f"[HF-{task.upper()}] Early stopping triggered.")
                break
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = round(time.perf_counter() - t0, 2)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with (out_dir / f"{task}_history.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        wr.writeheader()
        wr.writerows(history)

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7.5, 4.2))
        plt.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], marker="o", label="Train Loss")
        plt.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], marker="s", label="Val Loss")
        plt.title(f"Model 2 (Separate XLM-R) — {task.upper()} Loss Curves")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(alpha=0.35, linestyle="--")
        plt.tight_layout()
        plt.savefig(out_dir / f"{task}_loss_curves.png", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"[WARN] Plot skipped: {exc}")

    return {
        "task": task,
        "backbone": backbone,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 4),
        "trainable_params": params,
        "training_time_sec": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Model 2: Separate XLM-R LID & Sentiment")
    ap.add_argument("--config", default="configs/hf_pretrained.yaml")
    ap.add_argument("--task", choices=["lid", "sent", "all"], default="all")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tiny-model", action="store_true")
    ap.add_argument("--subword-only", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["learning_rate"] = args.lr

    out_dir = Path(cfg["paths"]["output_dir"])
    run_subword_study(cfg, out_dir)
    if args.subword_only:
        return

    tasks = ["lid", "sent"] if args.task == "all" else [args.task]
    summaries = []
    for t in tasks:
        summaries.append(train_single_task(cfg, t, tiny_model=args.tiny_model))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print("[HF Summary]", json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
