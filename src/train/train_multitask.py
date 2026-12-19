"""Reproducible training, ablation, weighting-sweep, and evaluation pipeline for Model 3."""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import ConcatDataset, DataLoader
from transformers import AutoConfig, AutoTokenizer

from src.data.loaders import SENTIMENT_IDS, read_jsonl
from src.models.multitask import (
    MultitaskCollator,
    MultitaskModel,
    MultitaskRawDataset,
    TaskAwareBatchSampler,
)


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


def seed_everything(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class UncertaintyWeighter(nn.Module):
    """Homoscedastic uncertainty weighting (Kendall et al., 2018) with log-var clamping."""

    def __init__(self, min_log_var: float = -4.0, max_log_var: float = 4.0) -> None:
        super().__init__()
        self.log_var_lid = nn.Parameter(torch.zeros(1))
        self.log_var_sent = nn.Parameter(torch.zeros(1))
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var

    def forward(
        self,
        lid_loss: Optional[torch.Tensor] = None,
        sent_loss: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        total = None
        if lid_loss is not None:
            s_lid = torch.clamp(self.log_var_lid, self.min_log_var, self.max_log_var).squeeze()
            term_lid = 0.5 * torch.exp(-s_lid) * lid_loss + 0.5 * s_lid
            total = term_lid
        if sent_loss is not None:
            s_sent = torch.clamp(self.log_var_sent, self.min_log_var, self.max_log_var).squeeze()
            term_sent = 0.5 * torch.exp(-s_sent) * sent_loss + 0.5 * s_sent
            total = term_sent if total is None else total + term_sent
        if total is None:
            raise ValueError("At least one of lid_loss or sent_loss must be provided.")
        return total


def compute_weighted_loss(
    lid_loss: Optional[torch.Tensor],
    sent_loss: Optional[torch.Tensor],
    weighting_strategy: str,
    lambda_lid: float,
    lambda_sent: float,
    uncertainty_weighter: Optional[UncertaintyWeighter] = None,
    dialect_loss: Optional[torch.Tensor] = None,
    lambda_dialect: float = 0.0,
) -> torch.Tensor:
    """Compute total task loss under fixed, proportional, or uncertainty weighting (+ optional dialect aux loss)."""
    if weighting_strategy == "uncertainty":
        if uncertainty_weighter is None:
            raise ValueError("uncertainty_weighter is required for 'uncertainty' strategy.")
        total = uncertainty_weighter(lid_loss=lid_loss, sent_loss=sent_loss)
        if dialect_loss is not None and lambda_dialect > 0:
            total = total + lambda_dialect * dialect_loss
        return total

    total = None
    if lid_loss is not None and lambda_lid > 0:
        term = lambda_lid * lid_loss
        total = term
    if sent_loss is not None and lambda_sent > 0:
        term = lambda_sent * sent_loss
        total = term if total is None else total + term
    if dialect_loss is not None and lambda_dialect > 0:
        term = lambda_dialect * dialect_loss
        total = term if total is None else total + term
    if total is None:
        # Fallback zero loss attached to graph if weights were 0
        ref = lid_loss if lid_loss is not None else sent_loss
        total = ref * 0.0
    return total


@torch.no_grad()
def evaluate_task(
    model: MultitaskModel,
    loader: Optional[DataLoader],
    task: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate LID Token Macro-F1 and/or Sentiment Macro-F1 on a DataLoader."""
    if loader is None:
        return {"available": False, "loss": None, "lid_f1": None, "sent_f1": None}

    model.eval()
    total_loss = 0.0
    batches = 0
    lid_ys: List[int] = []
    lid_ps: List[int] = []
    sent_ys: List[int] = []
    sent_ps: List[int] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        lid_labels = batch["lid_labels"].to(device) if task in {"lid", "both"} else None
        sent_labels = batch["sentiment_labels"].to(device) if task in {"sent", "both"} else None

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                task=task,
                lid_labels=lid_labels,
                sentiment_labels=sent_labels,
            )

        batch_loss = 0.0
        if out["lid_loss"] is not None:
            batch_loss += float(out["lid_loss"].item())
        if out["sent_loss"] is not None:
            batch_loss += float(out["sent_loss"].item())
        total_loss += batch_loss
        batches += 1

        if out["lid_logits"] is not None and lid_labels is not None:
            preds = out["lid_logits"].argmax(dim=-1)
            valid = lid_labels.ne(-100)
            if valid.any():
                lid_ys.extend(lid_labels[valid].cpu().tolist())
                lid_ps.extend(preds[valid].cpu().tolist())

        if out["sent_logits"] is not None and sent_labels is not None:
            preds = out["sent_logits"].argmax(dim=-1)
            valid = sent_labels.ne(-100)
            if valid.any():
                sent_ys.extend(sent_labels[valid].cpu().tolist())
                sent_ps.extend(preds[valid].cpu().tolist())

    lid_f1 = (
        float(f1_score(lid_ys, lid_ps, average="macro", labels=[0, 1, 2], zero_division=0))
        if lid_ys
        else None
    )
    sent_f1 = (
        float(f1_score(sent_ys, sent_ps, average="macro", labels=[0, 1, 2], zero_division=0))
        if sent_ys
        else None
    )
    return {
        "available": True,
        "loss": total_loss / max(1, batches),
        "lid_f1": lid_f1,
        "sent_f1": sent_f1,
    }


@torch.no_grad()
def measure_inference_speed(
    model: MultitaskModel,
    loader: Optional[DataLoader],
    task: str,
    device: torch.device,
    max_batches: int = 10,
) -> float:
    """Measure inference throughput in samples/second."""
    if loader is None:
        return 0.0
    model.eval()
    n_samples = 0
    t0 = time.perf_counter()
    for idx, batch in enumerate(loader):
        if idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            model(input_ids=input_ids, attention_mask=attention_mask, task=task)
        n_samples += input_ids.size(0)
    elapsed = max(1e-6, time.perf_counter() - t0)
    return round(n_samples / elapsed, 2)


def _load_tokenizer(backbone: str) -> AutoTokenizer:
    try:
        return AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(backbone)


def _build_model(
    cfg: Dict[str, Any],
    tiny_model: bool = False,
    tokenizer_vocab_size: Optional[int] = None,
    sent_class_weights: Optional[List[float]] = None,
) -> MultitaskModel:
    mc = cfg["model"]
    backbone = cfg.get("backbone", "xlm-roberta-base")
    config_override = None
    pretrained = True
    if tiny_model:
        pretrained = False
        from transformers import XLMRobertaConfig

        config_override = XLMRobertaConfig(
            vocab_size=tokenizer_vocab_size or 250002,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=128,
            max_position_embeddings=514,
        )
    return MultitaskModel(
        backbone=backbone,
        num_lid_labels=mc.get("num_lid_labels", 3),
        num_sent_labels=mc.get("num_sent_labels", 3),
        num_dialect_labels=mc.get("num_dialect_labels", 5),
        use_dialect_head=bool(mc.get("use_dialect_head", False)),
        lid_dropout=mc.get("lid_dropout", 0.1),
        sent_dropout=mc.get("sent_dropout", 0.2),
        pooling=mc.get("pooling", "mean"),
        sent_class_weights=sent_class_weights,
        sent_label_smoothing=float(mc.get("sent_label_smoothing", 0.0)),
        clean_sentiment_tokens=bool(mc.get("clean_sentiment_tokens", False)),
        pretrained=pretrained,
        config_override=config_override,
        base_config_path=cfg["paths"].get("base_config", "configs/base.yaml"),
    )


def _save_hf_model_card(save_dir: Path, cfg: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    """Create a Hugging Face Hub-ready README.md model card (v1.0) without uploading."""
    card = f"""---
language:
- ar
- en
tags:
- multitask-learning
- language-identification
- sentiment-analysis
- code-switching
- xlm-roberta
library_name: transformers
model_version: v1.0
---

# El-Klam-3la-Eh — Model 3: Joint Multitask Learning (`v1.0`)

Shared-encoder (`{cfg.get('backbone', 'xlm-roberta-base')}`) multitask model jointly trained for:
1. **Token-level Language Identification (LID):** `AR`, `EN`, `OTHER_NE`
2. **Sentence-level Sentiment Analysis:** `Positive`, `Negative`, `Neutral`

## Checkpoint Contents
- `multitask_model.pt`: PyTorch state dict, architecture config, and encoder config.
- `multitask_config.yaml`: Training and hyperparameter configuration.
- Tokenizer files (`tokenizer.json`, `sentencepiece.bpe.model`, etc.).

## Validation Metrics Recorded at Save Time
```json
{json.dumps(metrics, indent=2)}
```
"""
    (save_dir / "README.md").write_text(card, encoding="utf-8")


def plot_loss_curves(
    histories: Dict[str, List[Dict[str, Any]]],
    output_path: Path,
) -> None:
    """Save LID, Sentiment, and Combined loss curves to ``outputs/multitask/loss_curves.png``."""
    try:
        import matplotlib.pyplot as plt

        n_exps = len(histories)
        fig, axes = plt.subplots(1, max(1, n_exps), figsize=(6 * max(1, n_exps), 4.5), squeeze=False)
        for idx, (exp_id, hist) in enumerate(histories.items()):
            ax = axes[0][idx]
            epochs = [h["epoch"] for h in hist]
            if any(h["train_lid_loss"] is not None for h in hist):
                ax.plot(epochs, [h["train_lid_loss"] or 0.0 for h in hist], label="Train LID", linestyle="-")
                ax.plot(epochs, [h["val_lid_loss"] or 0.0 for h in hist], label="Val LID", linestyle="--")
            if any(h["train_sent_loss"] is not None for h in hist):
                ax.plot(epochs, [h["train_sent_loss"] or 0.0 for h in hist], label="Train Sent", linestyle="-")
                ax.plot(epochs, [h["val_sent_loss"] or 0.0 for h in hist], label="Val Sent", linestyle="--")
            ax.plot(epochs, [h["train_total_loss"] for h in hist], label="Train Combined", linewidth=2)
            ax.set_title(exp_id)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"[WARN] Could not save loss curves plot: {exc}")


def run_experiment(
    cfg: Dict[str, Any],
    mode: str = "joint",
    experiment_id: str = "joint_fixed",
    smoke_test: bool = False,
    tiny_model: bool = False,
    limit_train: Optional[int] = None,
    limit_val: Optional[int] = None,
    resume_path: Optional[str] = None,
    save_best_to: Optional[Path] = None,
    save_resume_state: bool = False,
) -> Dict[str, Any]:
    """Run a single training experiment (joint, lid_only, or sent_only)."""
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = cfg["training"]
    mc = cfg["model"]
    paths = cfg["paths"]

    backbone = cfg.get("backbone", "xlm-roberta-base")
    tokenizer = _load_tokenizer(backbone)
    collator = MultitaskCollator(tokenizer, max_length=int(mc.get("max_length", 128)))

    batch_size = int(tr["batch_size"])
    epochs = int(tr["epochs"])
    text_view = tr.get("text_view", "normalized")

    if smoke_test:
        limit_train = limit_train or 16
        limit_val = limit_val or 8
        epochs = min(epochs, 2)
        batch_size = min(batch_size, 4)

    lid_train_path = paths["stub"] if smoke_test else paths["lid_train"]
    sent_train_path = paths["stub"] if smoke_test else paths["sent_train"]
    lid_val_path = paths["stub"] if smoke_test else paths["lid_val"]
    sent_val_path = paths["stub"] if smoke_test else paths["sent_val"]
    both_val_path = paths["stub"] if smoke_test else paths.get("both_val")

    # Build training datasets & loader
    effective_ratio = 1.0 if mode == "lid_only" else 0.0 if mode == "sent_only" else 0.5
    batches_per_task = {"lid": 0, "sent": 0}

    clean_sent = bool(mc.get("clean_sentiment_tokens", False))
    if mode == "lid_only":
        train_ds = MultitaskRawDataset(lid_train_path, task="lid", text_view=text_view, limit=limit_train)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
        batches_per_task["lid"] = len(train_loader)
        lambda_lid, lambda_sent = 1.0, 0.0
    elif mode == "sent_only":
        train_ds = MultitaskRawDataset(sent_train_path, task="sent", text_view=text_view, limit=limit_train, clean_sentiment_tokens=clean_sent)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
        batches_per_task["sent"] = len(train_loader)
        lambda_lid, lambda_sent = 0.0, 1.0
    else:
        lid_ds = MultitaskRawDataset(lid_train_path, task="lid", text_view=text_view, limit=limit_train)
        sent_ds = MultitaskRawDataset(sent_train_path, task="sent", text_view=text_view, limit=limit_train, clean_sentiment_tokens=clean_sent)
        concat_ds = ConcatDataset([lid_ds, sent_ds])
        sampler = TaskAwareBatchSampler(
            lid_size=len(lid_ds),
            sent_size=len(sent_ds),
            batch_size=batch_size,
            strategy=tr.get("sampling_strategy", "proportional"),
            alpha=float(tr.get("sampling_alpha", 0.5)),
            lid_ratio=float(tr.get("sampling_ratio", 0.5)),
            seed=seed,
        )
        effective_ratio = sampler.effective_ratio
        batches_per_task = dict(sampler.batches_per_task)
        train_loader = DataLoader(concat_ds, batch_sampler=sampler, collate_fn=collator)
        lambda_lid = float(tr.get("lambda_lid", 1.0))
        lambda_sent = float(tr.get("lambda_sent", 1.0))
        if tr.get("weighting_strategy", "fixed") == "proportional":
            tot_b = max(1, batches_per_task["lid"] + batches_per_task["sent"])
            lambda_lid *= 0.5 * tot_b / max(1, batches_per_task["lid"])
            lambda_sent *= 0.5 * tot_b / max(1, batches_per_task["sent"])

    lambda_dialect = float(tr.get("lambda_dialect", 0.0)) if bool(mc.get("use_dialect_head", False)) and mode != "lid_only" else 0.0
    print(
        f"[{experiment_id}] mode={mode} weighting={tr.get('weighting_strategy', 'fixed')} "
        f"sampling={tr.get('sampling_strategy', 'proportional')} "
        f"batches_per_task={batches_per_task} effective_lid_ratio={effective_ratio:.3f} lambda_dialect={lambda_dialect}"
    )

    # Build validation loaders
    lid_val_loader = DataLoader(
        MultitaskRawDataset(lid_val_path, task="lid", text_view=text_view, limit=limit_val),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    sent_val_loader = DataLoader(
        MultitaskRawDataset(sent_val_path, task="sent", text_view=text_view, limit=limit_val, clean_sentiment_tokens=clean_sent),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    both_val_loader = None
    if both_val_path and Path(both_val_path).exists():
        both_val_loader = DataLoader(
            MultitaskRawDataset(both_val_path, task="both", text_view=text_view, limit=limit_val),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
        )
    else:
        print("[WARN] Joint validation file (both_val.jsonl) not found; joint validation metrics will be marked NA.")

    sent_class_weights = (
        compute_sent_class_weights(sent_train_path, power=float(tr.get("class_weight_power", 0.5)))
        if bool(tr.get("use_class_weights", False)) and mode != "lid_only" and not smoke_test
        else None
    )
    model = _build_model(
        cfg,
        tiny_model=tiny_model,
        tokenizer_vocab_size=tokenizer.vocab_size,
        sent_class_weights=sent_class_weights,
    ).to(device)
    enc = model.shared_encoder.encoder
    use_gc = bool(tr.get("gradient_checkpointing", False)) and hasattr(enc, "gradient_checkpointing_enable")
    if use_gc:
        enc.gradient_checkpointing_enable()
    if bool(tr.get("freeze_embeddings", False)) and hasattr(enc, "embeddings"):
        for p in enc.embeddings.parameters():
            p.requires_grad = False
        if use_gc and hasattr(enc, "enable_input_require_grads"):
            enc.enable_input_require_grads()
    n_freeze = int(tr.get("freeze_bottom_layers", 0))
    if n_freeze > 0 and hasattr(enc, "encoder") and hasattr(enc.encoder, "layer"):
        for layer in enc.encoder.layer[:n_freeze]:
            for p in layer.parameters():
                p.requires_grad = False

    weighting_strategy = tr.get("weighting_strategy", "fixed")
    uncertainty_weighter = (
        UncertaintyWeighter().to(device) if weighting_strategy == "uncertainty" and mode == "joint" else None
    )

    param_groups = [
        {"params": [p for p in model.shared_encoder.parameters() if p.requires_grad], "lr": float(tr["learning_rate"])},
        {"params": [p for p in model.lid_head.parameters() if p.requires_grad], "lr": float(tr.get("head_learning_rate", tr["learning_rate"]))},
        {"params": [p for p in model.sent_head.parameters() if p.requires_grad], "lr": float(tr.get("head_learning_rate", tr["learning_rate"]))},
    ]
    if model.dialect_head is not None:
        param_groups.append(
            {"params": model.dialect_head.parameters(), "lr": float(tr.get("head_learning_rate", tr["learning_rate"]))}
        )
    if uncertainty_weighter is not None:
        param_groups.append(
            {"params": uncertainty_weighter.parameters(), "lr": float(tr.get("head_learning_rate", 1e-3)), "weight_decay": 0.0}
        )

    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(tr.get("weight_decay", 0.01)))
    grad_accum = max(1, int(tr.get("gradient_accumulation_steps", 1)))
    total_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup_steps = max(1, int(total_steps * float(tr.get("warmup_ratio", 0.1))))

    if tr.get("lr_schedule", "linear") == "cosine":
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    else:
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(tr.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    best_lid_f1 = 0.0
    best_sent_f1 = 0.0
    stale = 0
    history: List[Dict[str, Any]] = []

    out_dir = Path(paths["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(save_best_to or paths["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_file = ckpt_dir / "last_state.pt"

    if resume_path and Path(resume_path).exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if uncertainty_weighter is not None and state.get("uncertainty_state_dict"):
            uncertainty_weighter.load_state_dict(state["uncertainty_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_score = float(state.get("best_score", -1.0))
        best_epoch = int(state.get("best_epoch", 0))
        history = list(state.get("history", []))
        print(f"[INFO] Resumed from {resume_path} at epoch {start_epoch}")

    t_start = time.perf_counter()
    eval_freq = max(1, int(tr.get("eval_frequency", 1)))
    patience = int(tr.get("patience", 2))
    min_delta = float(tr.get("min_delta", 0.0005))

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss_acc = 0.0
        lid_loss_acc, lid_batches = 0.0, 0
        sent_loss_acc, sent_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            batch_task = batch["task"]
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            lid_labels = batch["lid_labels"].to(device) if batch_task in {"lid", "both"} else None
            sent_labels = batch["sentiment_labels"].to(device) if batch_task in {"sent", "both"} else None
            dialect_labels = (
                batch["dialect_labels"].to(device)
                if (batch_task in {"sent", "both"} and model.dialect_head is not None and lambda_dialect > 0)
                else None
            )

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    task=batch_task,
                    lid_labels=lid_labels,
                    sentiment_labels=sent_labels,
                    dialect_labels=dialect_labels,
                )
                loss = compute_weighted_loss(
                    out["lid_loss"],
                    out["sent_loss"],
                    weighting_strategy=weighting_strategy,
                    lambda_lid=lambda_lid,
                    lambda_sent=lambda_sent,
                    uncertainty_weighter=uncertainty_weighter,
                    dialect_loss=out.get("dialect_loss"),
                    lambda_dialect=lambda_dialect,
                )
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

            total_loss_acc += float(loss.item())
            if out["lid_loss"] is not None:
                lid_loss_acc += float(out["lid_loss"].item())
                lid_batches += 1
            if out["sent_loss"] is not None:
                sent_loss_acc += float(out["sent_loss"].item())
                sent_batches += 1

        train_total_loss = total_loss_acc / max(1, len(train_loader))
        train_lid_loss = lid_loss_acc / lid_batches if lid_batches else None
        train_sent_loss = sent_loss_acc / sent_batches if sent_batches else None

        if epoch % eval_freq == 0 or epoch == epochs:
            val_lid = evaluate_task(model, lid_val_loader if mode in {"lid_only", "joint"} else None, "lid", device)
            val_sent = evaluate_task(model, sent_val_loader if mode in {"sent_only", "joint"} else None, "sent", device)
            val_both = evaluate_task(model, both_val_loader if mode == "joint" else None, "both", device)

            # Select best checkpoint on full validation splits (lid_val + sent_val); both_val is logged separately
            if mode == "lid_only":
                lid_f1_score = val_lid["lid_f1"] or 0.0
                sent_f1_score = 0.0
                combined_score = lid_f1_score
            elif mode == "sent_only":
                lid_f1_score = 0.0
                sent_f1_score = val_sent["sent_f1"] or 0.0
                combined_score = sent_f1_score
            else:
                lid_f1_score = val_lid["lid_f1"] or 0.0
                sent_f1_score = val_sent["sent_f1"] or 0.0
                combined_score = 0.5 * (lid_f1_score + sent_f1_score)

            row = {
                "epoch": epoch,
                "train_total_loss": round(train_total_loss, 5),
                "train_lid_loss": round(train_lid_loss, 5) if train_lid_loss is not None else None,
                "train_sent_loss": round(train_sent_loss, 5) if train_sent_loss is not None else None,
                "val_lid_loss": round(val_lid["loss"], 5) if val_lid["loss"] is not None else None,
                "val_sent_loss": round(val_sent["loss"], 5) if val_sent["loss"] is not None else None,
                "val_lid_f1": round(val_lid["lid_f1"], 5) if val_lid["lid_f1"] is not None else None,
                "val_sent_f1": round(val_sent["sent_f1"], 5) if val_sent["sent_f1"] is not None else None,
                "joint_lid_f1": round(val_both["lid_f1"], 5) if val_both["lid_f1"] is not None else None,
                "joint_sent_f1": round(val_both["sent_f1"], 5) if val_both["sent_f1"] is not None else None,
                "combined_score": round(combined_score, 5),
            }
            history.append(row)
            print(f"[{experiment_id}] Epoch {epoch}/{epochs}: {row}", flush=True)

            if combined_score > best_score + min_delta:
                best_score = combined_score
                best_epoch = epoch
                best_lid_f1 = val_lid["lid_f1"] if val_lid["lid_f1"] is not None else lid_f1_score
                best_sent_f1 = val_sent["sent_f1"] if val_sent["sent_f1"] is not None else sent_f1_score
                stale = 0

                model.save_checkpoint(
                    ckpt_dir,
                    extra_metadata={
                        "experiment_id": experiment_id,
                        "mode": mode,
                        "best_epoch": best_epoch,
                        "best_score": best_score,
                        "lid_token_f1": best_lid_f1,
                        "sent_macro_f1": best_sent_f1,
                    },
                )
                tokenizer.save_pretrained(ckpt_dir)
                with (ckpt_dir / "multitask_config.yaml").open("w", encoding="utf-8") as f:
                    yaml.safe_dump(cfg, f, sort_keys=False)
                _save_hf_model_card(ckpt_dir, cfg, row)
            else:
                stale += 1

            if save_resume_state:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "uncertainty_state_dict": uncertainty_weighter.state_dict() if uncertainty_weighter else None,
                        "best_score": best_score,
                        "best_epoch": best_epoch,
                        "history": history,
                    },
                    resume_file,
                )

            if stale >= patience:
                print(f"[{experiment_id}] Early stopping triggered at epoch {epoch}.")
                break
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if history:
        with (out_dir / f"{experiment_id}_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    training_time = round(time.perf_counter() - t_start, 2)
    speed = measure_inference_speed(model, both_val_loader or lid_val_loader, "both" if mode == "joint" else ("lid" if mode == "lid_only" else "sent"), device)

    return {
        "experiment_id": experiment_id,
        "mode": mode,
        "weighting_strategy": weighting_strategy,
        "lambda_lid": lambda_lid,
        "lambda_sent": lambda_sent,
        "sampling_strategy": tr.get("sampling_strategy", "proportional") if mode == "joint" else mode,
        "sampling_ratio": round(effective_ratio, 4),
        "learning_rate": tr["learning_rate"],
        "epochs": len(history),
        "lid_token_f1": round(best_lid_f1, 4) if mode in {"lid_only", "joint"} else "NA",
        "sent_macro_f1": round(best_sent_f1, 4) if mode in {"sent_only", "joint"} else "NA",
        "combined_score": round(best_score, 4),
        "training_time_sec": training_time,
        "best_epoch": best_epoch,
        "param_count": model.count_parameters()["trainable"],
        "inference_samples_per_sec": speed,
        "history": history,
    }


def write_comparison_csv(results: List[Dict[str, Any]], output_path: Path) -> None:
    """Write comparison_vs_separate.csv with NA for unavailable external baselines."""
    by_mode = {r["mode"]: r for r in results}
    joint = next((r for r in results if r["mode"] == "joint"), None)
    lid_only = by_mode.get("lid_only")
    sent_only = by_mode.get("sent_only")

    transfer_note = "NA (requires both single-task and joint runs)"
    if joint and lid_only and sent_only:
        lid_diff = float(joint["lid_token_f1"]) - float(lid_only["lid_token_f1"])
        sent_diff = float(joint["sent_macro_f1"]) - float(sent_only["sent_macro_f1"])
        transfer_note = f"LID delta={lid_diff:+.4f}, Sent delta={sent_diff:+.4f}"

    rows = []
    for label, r in [
        ("Model3_Joint_Multitask", joint),
        ("Model3_LID_Only_Ablation", lid_only),
        ("Model3_Sentiment_Only_Ablation", sent_only),
    ]:
        if r is not None:
            rows.append(
                {
                    "model": label,
                    "lid_token_f1": r["lid_token_f1"],
                    "sent_macro_f1": r["sent_macro_f1"],
                    "combined_score": r["combined_score"],
                    "trainable_params": r["param_count"],
                    "training_time_sec": r["training_time_sec"],
                    "inference_samples_per_sec": r["inference_samples_per_sec"],
                    "transfer_interpretation": transfer_note if label == "Model3_Joint_Multitask" else "Single-task control",
                }
            )

    # External baselines from M2 / M3: never fabricate results
    for ext in ["Model1_Scratch_Transformer_M2", "Model2_Separate_XLMR_M3"]:
        rows.append(
            {
                "model": ext,
                "lid_token_f1": "NA",
                "sent_macro_f1": "NA",
                "combined_score": "NA",
                "trainable_params": "NA",
                "training_time_sec": "NA",
                "inference_samples_per_sec": "NA",
                "transfer_interpretation": "External team baseline not provided in repo",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Model 3: Joint Multitask Learning")
    ap.add_argument("--config", default="configs/multitask.yaml")
    ap.add_argument("--mode", choices=["joint", "lid_only", "sent_only"], default="joint")
    ap.add_argument("--weighting-strategy", choices=["fixed", "proportional", "uncertainty"], default=None)
    ap.add_argument("--sampling-strategy", choices=["proportional", "temperature", "alternating", "fixed_ratio"], default=None)
    ap.add_argument("--lambda-lid", type=float, default=None)
    ap.add_argument("--lambda-sent", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--checkpoint-dir", type=str, default=None)
    ap.add_argument("--exp-name", type=str, default=None)
    ap.add_argument("--text-view", choices=["raw", "normalized"], default=None)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--save-resume", action="store_true", help="Also write 3GB last_state.pt after each epoch")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--tiny-model", action="store_true", help="Use tiny 1-layer config for fast CPU smoke tests")
    ap.add_argument("--sweep", action="store_true", help="Run weighting/sampling/ablation sweep")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tr = cfg["training"]
    if args.weighting_strategy:
        tr["weighting_strategy"] = args.weighting_strategy
    if args.sampling_strategy:
        tr["sampling_strategy"] = args.sampling_strategy
    if args.lambda_lid is not None:
        tr["lambda_lid"] = args.lambda_lid
    if args.lambda_sent is not None:
        tr["lambda_sent"] = args.lambda_sent
    if args.epochs is not None:
        tr["epochs"] = args.epochs
    if args.batch_size is not None:
        tr["batch_size"] = args.batch_size
    if args.lr is not None:
        tr["learning_rate"] = args.lr
    if args.text_view is not None:
        tr["text_view"] = args.text_view

    if args.checkpoint_dir is not None:
        cfg["paths"]["checkpoint_dir"] = args.checkpoint_dir

    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.sweep:
        exp_id = args.exp_name or f"{args.mode}_{tr['weighting_strategy']}"
        res = run_experiment(
            cfg,
            mode=args.mode,
            experiment_id=exp_id,
            smoke_test=args.smoke_test,
            tiny_model=args.tiny_model,
            limit_train=args.limit_train,
            limit_val=args.limit_val,
            resume_path=args.resume,
            save_resume_state=args.save_resume,
        )
        # Named experiments never overwrite the primary run's artifacts
        plot_name = f"{exp_id}_loss_curves.png" if args.exp_name else "loss_curves.png"
        summ_name = f"{exp_id}_summary.csv" if args.exp_name else "last_run_summary.csv"
        plot_loss_curves({exp_id: res["history"]}, out_dir / plot_name)
        summary_row = {k: v for k, v in res.items() if k != "history"}
        with (out_dir / summ_name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
            writer.writeheader()
            writer.writerow(summary_row)
        print(f"Finished {exp_id}: {summary_row}")
        return

    # Full sweep: ablations + fixed weights + proportional + uncertainty
    sweep_specs = [
        ("lid_only", "lid_only", "fixed", 1.0, 0.0, "proportional"),
        ("sent_only", "sent_only", "fixed", 0.0, 1.0, "proportional"),
        ("joint_fixed_1_1", "joint", "fixed", 1.0, 1.0, "alternating"),
        ("joint_fixed_05_1", "joint", "fixed", 0.5, 1.0, "alternating"),
        ("joint_fixed_1_2", "joint", "fixed", 1.0, 2.0, "alternating"),
        ("joint_proportional", "joint", "proportional", 1.0, 1.0, "proportional"),
        ("joint_uncertainty", "joint", "uncertainty", 1.0, 1.0, "proportional"),
    ]

    all_results: List[Dict[str, Any]] = []
    histories: Dict[str, List[Dict[str, Any]]] = {}
    best_joint_score = -1.0

    for exp_id, mode, w_strat, l_lid, l_sent, s_strat in sweep_specs:
        sub_cfg = yaml.safe_load(yaml.safe_dump(cfg))
        sub_cfg["training"]["weighting_strategy"] = w_strat
        sub_cfg["training"]["lambda_lid"] = l_lid
        sub_cfg["training"]["lambda_sent"] = l_sent
        sub_cfg["training"]["sampling_strategy"] = s_strat

        exp_ckpt_dir = Path(cfg["paths"]["checkpoint_dir"]).parent / f"multitask_{exp_id}"
        res = run_experiment(
            sub_cfg,
            mode=mode,
            experiment_id=exp_id,
            smoke_test=args.smoke_test,
            tiny_model=args.tiny_model,
            limit_train=args.limit_train,
            limit_val=args.limit_val,
            save_best_to=exp_ckpt_dir,
        )
        histories[exp_id] = res["history"]
        all_results.append(res)

        if mode == "joint" and float(res["combined_score"]) > best_joint_score:
            best_joint_score = float(res["combined_score"])
            # Copy best joint checkpoint to checkpoints/multitask_best/
            best_dir = Path(cfg["paths"]["checkpoint_dir"])
            best_dir.mkdir(parents=True, exist_ok=True)
            for item in exp_ckpt_dir.iterdir():
                if item.is_file() and item.name != "last_state.pt":
                    (best_dir / item.name).write_bytes(item.read_bytes())

    search_fields = [
        "experiment_id",
        "weighting_strategy",
        "lambda_lid",
        "lambda_sent",
        "sampling_strategy",
        "sampling_ratio",
        "learning_rate",
        "epochs",
        "lid_token_f1",
        "sent_macro_f1",
        "combined_score",
        "training_time_sec",
        "best_epoch",
    ]
    with (out_dir / "weighting_search.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=search_fields)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r[k] for k in search_fields})

    plot_loss_curves(histories, out_dir / "loss_curves.png")
    write_comparison_csv(all_results, out_dir / "comparison_vs_separate.csv")
    print(f"Sweep complete. Artifacts saved in {out_dir}")


if __name__ == "__main__":
    main()
