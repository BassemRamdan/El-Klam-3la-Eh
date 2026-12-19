"""Separate HuggingFace AutoModel wrappers for Model 2 (LID & Sentiment)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class HFTokenTagger(nn.Module):
    """Separate pretrained encoder with token-level linear LID classifier and feature hook."""

    def __init__(
        self,
        backbone: str = "xlm-roberta-base",
        num_labels: int = 3,
        dropout: float = 0.1,
        pretrained: bool = True,
        config_override: Optional[AutoConfig] = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        if config_override is not None:
            self.config = config_override
            self.encoder = AutoModel.from_config(config_override)
        elif pretrained:
            try:
                self.encoder = AutoModel.from_pretrained(backbone, local_files_only=True)
            except Exception:
                self.encoder = AutoModel.from_pretrained(backbone)
            self.config = self.encoder.config
        else:
            self.config = AutoConfig.from_pretrained(backbone)
            self.encoder = AutoModel.from_config(self.config)

        hidden = int(self.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        self.model_config: Dict[str, Any] = {
            "backbone": backbone,
            "num_labels": num_labels,
            "dropout": dropout,
            "task": "lid",
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        extra_token_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        seq = out.last_hidden_state
        if extra_token_features is not None:
            seq = seq + extra_token_features
        logits = self.classifier(self.dropout(seq))
        loss = None
        if labels is not None and (labels != -100).any():
            loss = self.loss_fn(logits.view(-1, self.classifier.out_features), labels.view(-1))
        return {"logits": logits, "loss": loss}

    def save_checkpoint(self, save_dir: Union[str, Path], extra_metadata: Optional[dict] = None) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.state_dict(),
            "model_config": self.model_config,
            "encoder_config": self.config.to_dict(),
        }
        if extra_metadata:
            payload.update(extra_metadata)
        ckpt_path = out_dir / "model.pt"
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def load_checkpoint(cls, save_dir: Union[str, Path], device: Optional[Union[str, torch.device]] = None) -> "HFTokenTagger":
        ckpt_path = Path(save_dir)
        if ckpt_path.is_dir():
            ckpt_path = ckpt_path / "model.pt"
        map_loc = device or ("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(ckpt_path, map_location=map_loc, weights_only=False)
        cfg = payload["model_config"]
        enc_cfg = AutoConfig.for_model(**payload["encoder_config"])
        with torch.device("meta"):
            model = cls(
                backbone=cfg["backbone"],
                num_labels=cfg["num_labels"],
                dropout=cfg["dropout"],
                pretrained=False,
                config_override=enc_cfg,
            )
        model.load_state_dict(payload["model_state_dict"], assign=True)
        for mod in model.modules():
            for name, buf in list(mod._buffers.items()):
                if buf is not None and buf.is_meta:
                    val = torch.arange(buf.shape[1], device=map_loc).unsqueeze(0) if name == "position_ids" and buf.ndim == 2 else torch.zeros_like(buf, device=map_loc)
                    mod.register_buffer(name, val, persistent=False)
        model.to(map_loc)
        return model


class HFSentimentClassifier(nn.Module):
    """Separate pretrained encoder with configurable pooling, class weighting & label smoothing for Sentiment."""

    def __init__(
        self,
        backbone: str = "xlm-roberta-base",
        num_labels: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean",
        class_weights: Optional[List[float]] = None,
        label_smoothing: float = 0.0,
        clean_sentiment_tokens: bool = False,
        pretrained: bool = True,
        config_override: Optional[AutoConfig] = None,
    ) -> None:
        super().__init__()
        if pooling not in {"cls", "mean", "cls_mean"}:
            raise ValueError(f"Unsupported pooling='{pooling}'")
        self.backbone_name = backbone
        self.pooling = pooling
        if config_override is not None:
            self.config = config_override
            self.encoder = AutoModel.from_config(config_override)
        elif pretrained:
            try:
                self.encoder = AutoModel.from_pretrained(backbone, local_files_only=True)
            except Exception:
                self.encoder = AutoModel.from_pretrained(backbone)
            self.config = self.encoder.config
        else:
            self.config = AutoConfig.from_pretrained(backbone)
            self.encoder = AutoModel.from_config(self.config)

        hidden = int(self.config.hidden_size)
        in_dim = hidden * 2 if pooling == "cls_mean" else hidden
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_labels),
        )
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.loss_fn = nn.CrossEntropyLoss(
            weight=weight_tensor,
            ignore_index=-100,
            label_smoothing=float(label_smoothing),
        )
        self.model_config: Dict[str, Any] = {
            "backbone": backbone,
            "num_labels": num_labels,
            "dropout": dropout,
            "pooling": pooling,
            "class_weights": list(class_weights) if class_weights else None,
            "label_smoothing": float(label_smoothing),
            "clean_sentiment_tokens": bool(clean_sentiment_tokens),
            "task": "sent",
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        seq = out.last_hidden_state
        if self.pooling == "cls":
            pooled = seq[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).to(seq.dtype)
            mean_pooled = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.cat([seq[:, 0, :], mean_pooled], dim=-1) if self.pooling == "cls_mean" else mean_pooled
        logits = self.classifier(pooled)
        loss = None
        if labels is not None and (labels != -100).any():
            loss = self.loss_fn(logits, labels)
        return {"logits": logits, "loss": loss}

    def save_checkpoint(self, save_dir: Union[str, Path], extra_metadata: Optional[dict] = None) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.state_dict(),
            "model_config": self.model_config,
            "encoder_config": self.config.to_dict(),
        }
        if extra_metadata:
            payload.update(extra_metadata)
        ckpt_path = out_dir / "model.pt"
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def load_checkpoint(cls, save_dir: Union[str, Path], device: Optional[Union[str, torch.device]] = None) -> "HFSentimentClassifier":
        ckpt_path = Path(save_dir)
        if ckpt_path.is_dir():
            ckpt_path = ckpt_path / "model.pt"
        map_loc = device or ("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(ckpt_path, map_location=map_loc, weights_only=False)
        cfg = payload["model_config"]
        enc_cfg = AutoConfig.for_model(**payload["encoder_config"])
        with torch.device("meta"):
            model = cls(
                backbone=cfg["backbone"],
                num_labels=cfg["num_labels"],
                dropout=cfg["dropout"],
                pooling=cfg.get("pooling", "mean"),
                class_weights=cfg.get("class_weights"),
                label_smoothing=cfg.get("label_smoothing", 0.0),
                clean_sentiment_tokens=cfg.get("clean_sentiment_tokens", False),
                pretrained=False,
                config_override=enc_cfg,
            )
        model.load_state_dict(payload["model_state_dict"], assign=True)
        for mod in model.modules():
            for name, buf in list(mod._buffers.items()):
                if buf is not None and buf.is_meta:
                    val = torch.arange(buf.shape[1], device=map_loc).unsqueeze(0) if name == "position_ids" and buf.ndim == 2 else torch.zeros_like(buf, device=map_loc)
                    mod.register_buffer(name, val, persistent=False)
        model.to(map_loc)
        return model
