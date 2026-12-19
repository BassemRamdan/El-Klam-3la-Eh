"""Joint Multitask Model combining one SharedEncoder with LID, Sentiment, and optional Auxiliary Dialect heads."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from transformers import AutoConfig

from .heads import DialectHead, LIDHead, SentimentHead
from .shared_encoder import SharedEncoder


class MultitaskModel(nn.Module):
    """Shared-encoder multitask model for Token-Level LID, Sentiment, and optional Dialect conditioning."""

    def __init__(
        self,
        backbone: Optional[str] = None,
        num_lid_labels: int = 3,
        num_sent_labels: int = 3,
        num_dialect_labels: int = 5,
        use_dialect_head: bool = False,
        lid_dropout: float = 0.1,
        sent_dropout: float = 0.2,
        pooling: str = "mean",
        ignore_index: int = -100,
        sent_class_weights: Optional[List[float]] = None,
        sent_label_smoothing: float = 0.0,
        clean_sentiment_tokens: bool = False,
        pretrained: bool = True,
        config_override: Optional[AutoConfig] = None,
        base_config_path: Union[str, Path] = "configs/base.yaml",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.pooling = pooling
        self.ignore_index = ignore_index
        self.use_dialect_head = use_dialect_head

        self.shared_encoder = SharedEncoder(
            backbone=backbone,
            pretrained=pretrained,
            config_override=config_override,
            base_config_path=base_config_path,
        )
        hidden_size = self.shared_encoder.hidden_size

        self.lid_head = LIDHead(
            hidden_size=hidden_size,
            num_labels=num_lid_labels,
            dropout=lid_dropout,
            ignore_index=ignore_index,
        )
        self.sent_head = SentimentHead(
            hidden_size=hidden_size,
            num_labels=num_sent_labels,
            dropout=sent_dropout,
            pooling=pooling,
            ignore_index=ignore_index,
            class_weights=sent_class_weights,
            label_smoothing=sent_label_smoothing,
        )
        self.dialect_head = (
            DialectHead(
                hidden_size=hidden_size,
                num_labels=num_dialect_labels,
                dropout=sent_dropout,
                pooling=pooling,
                ignore_index=ignore_index,
            )
            if use_dialect_head
            else None
        )

        self.model_config: Dict[str, Any] = {
            "backbone": self.shared_encoder.backbone_name,
            "hidden_size": hidden_size,
            "num_lid_labels": num_lid_labels,
            "num_sent_labels": num_sent_labels,
            "num_dialect_labels": num_dialect_labels,
            "use_dialect_head": use_dialect_head,
            "lid_dropout": lid_dropout,
            "sent_dropout": sent_dropout,
            "pooling": pooling,
            "ignore_index": ignore_index,
            "sent_class_weights": list(sent_class_weights) if sent_class_weights else None,
            "sent_label_smoothing": float(sent_label_smoothing),
            "clean_sentiment_tokens": bool(clean_sentiment_tokens),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: str = "both",
        lid_labels: Optional[torch.Tensor] = None,
        sentiment_labels: Optional[torch.Tensor] = None,
        dialect_labels: Optional[torch.Tensor] = None,
        extra_token_features: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        if task not in {"lid", "sent", "both"}:
            raise ValueError(f"Unsupported task='{task}'; expected 'lid', 'sent', or 'both'.")

        enc_out = self.shared_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            extra_token_features=extra_token_features,
            output_hidden_states=output_hidden_states,
        )
        sequence_output = enc_out["last_hidden_state"]

        lid_logits = None
        lid_loss = None
        sent_logits = None
        sent_loss = None
        dialect_logits = None
        dialect_loss = None

        if task in {"lid", "both"}:
            lid_out = self.lid_head(sequence_output, labels=lid_labels)
            lid_logits = lid_out["logits"]
            lid_loss = lid_out["loss"]

        if task in {"sent", "both"}:
            sent_out = self.sent_head(sequence_output, attention_mask, labels=sentiment_labels)
            sent_logits = sent_out["logits"]
            sent_loss = sent_out["loss"]
            if self.dialect_head is not None and (dialect_labels is not None or task == "both"):
                d_out = self.dialect_head(sequence_output, attention_mask, labels=dialect_labels)
                dialect_logits = d_out["logits"]
                dialect_loss = d_out["loss"]

        result: Dict[str, Any] = {
            "lid_logits": lid_logits,
            "sent_logits": sent_logits,
            "dialect_logits": dialect_logits,
            "lid_loss": lid_loss,
            "sent_loss": sent_loss,
            "dialect_loss": dialect_loss,
            "last_hidden_state": sequence_output,
            "attention_mask": attention_mask,
        }
        if "hidden_states" in enc_out:
            result["hidden_states"] = enc_out["hidden_states"]
        return result

    def count_parameters(self) -> Dict[str, int]:
        def _count(mod: Optional[nn.Module]) -> int:
            return sum(p.numel() for p in mod.parameters() if p.requires_grad) if mod is not None else 0

        out = {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "shared_encoder": _count(self.shared_encoder),
            "lid_head": _count(self.lid_head),
            "sent_head": _count(self.sent_head),
        }
        if self.dialect_head is not None:
            out["dialect_head"] = _count(self.dialect_head)
        return out

    def save_checkpoint(
        self,
        save_dir: Union[str, Path],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "model_state_dict": self.state_dict(),
            "model_config": self.model_config,
            "encoder_config": self.shared_encoder.config.to_dict(),
        }
        if extra_metadata:
            payload.update(extra_metadata)
        ckpt_path = out_dir / "multitask_model.pt"
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
        pretrained_backbone: bool = False,
    ) -> "MultitaskModel":
        ckpt_path = Path(checkpoint_path)
        if ckpt_path.is_dir():
            ckpt_path = ckpt_path / "multitask_model.pt"
        map_loc = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            payload = torch.load(ckpt_path, map_location=map_loc, weights_only=False, mmap=True)
        except Exception:
            payload = torch.load(ckpt_path, map_location=map_loc, weights_only=False)
        cfg = payload["model_config"]

        enc_cfg = None
        if "encoder_config" in payload and not pretrained_backbone:
            enc_cfg = AutoConfig.for_model(**payload["encoder_config"]) if "model_type" in payload["encoder_config"] else None
            if enc_cfg is None:
                from transformers import PretrainedConfig
                enc_cfg = PretrainedConfig.from_dict(payload["encoder_config"])

        with torch.device("meta"):
            model = cls(
                backbone=cfg.get("backbone"),
                num_lid_labels=cfg.get("num_lid_labels", 3),
                num_sent_labels=cfg.get("num_sent_labels", 3),
                num_dialect_labels=cfg.get("num_dialect_labels", 5),
                use_dialect_head=cfg.get("use_dialect_head", False),
                lid_dropout=cfg.get("lid_dropout", 0.1),
                sent_dropout=cfg.get("sent_dropout", 0.2),
                pooling=cfg.get("pooling", "mean"),
                ignore_index=cfg.get("ignore_index", -100),
                sent_class_weights=cfg.get("sent_class_weights"),
                sent_label_smoothing=cfg.get("sent_label_smoothing", 0.0),
                clean_sentiment_tokens=cfg.get("clean_sentiment_tokens", False),
                pretrained=pretrained_backbone,
                config_override=enc_cfg,
            )
        model.load_state_dict(payload["model_state_dict"], assign=True)
        for mod in model.modules():
            for name, buf in list(mod._buffers.items()):
                if buf is not None and buf.is_meta:
                    if name == "position_ids" and buf.ndim == 2:
                        mod.register_buffer(
                            name,
                            torch.arange(buf.shape[1], device=map_loc).unsqueeze(0),
                            persistent=False,
                        )
                    else:
                        mod.register_buffer(name, torch.zeros_like(buf, device=map_loc), persistent=False)
        model.to(map_loc)
        return model
