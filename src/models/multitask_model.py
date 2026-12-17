"""Joint Multitask Model combining one SharedEncoder with LID and Sentiment heads."""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
from transformers import AutoConfig

from .heads import LIDHead, SentimentHead
from .shared_encoder import SharedEncoder


class MultitaskModel(nn.Module):
    """Shared-encoder multitask model for Token-Level LID and Sentence-Level Sentiment.

    Supports LID-only, sentiment-only, and joint forward passes. When a single task
    is requested (``task='lid'`` or ``task='sent'``), the inactive head is not
    executed, guaranteeing strict gradient isolation.
    """

    def __init__(
        self,
        backbone: Optional[str] = None,
        num_lid_labels: int = 3,
        num_sent_labels: int = 3,
        lid_dropout: float = 0.1,
        sent_dropout: float = 0.2,
        pooling: str = "mean",
        ignore_index: int = -100,
        pretrained: bool = True,
        config_override: Optional[AutoConfig] = None,
        base_config_path: Union[str, Path] = "configs/base.yaml",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.pooling = pooling
        self.ignore_index = ignore_index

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
        )

        self.model_config: Dict[str, Any] = {
            "backbone": self.shared_encoder.backbone_name,
            "hidden_size": hidden_size,
            "num_lid_labels": num_lid_labels,
            "num_sent_labels": num_sent_labels,
            "lid_dropout": lid_dropout,
            "sent_dropout": sent_dropout,
            "pooling": pooling,
            "ignore_index": ignore_index,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: str = "both",
        lid_labels: Optional[torch.Tensor] = None,
        sentiment_labels: Optional[torch.Tensor] = None,
        extra_token_features: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        """Run shared encoder and active task head(s).

        Args:
            input_ids: Token IDs of shape ``[B, L]``.
            attention_mask: Attention mask of shape ``[B, L]``.
            task: One of ``'lid'``, ``'sent'``, or ``'both'``.
            lid_labels: Optional token labels ``[B, L]`` (``-100`` for ignored tokens).
            sentiment_labels: Optional sentence labels ``[B]`` (``-100`` for ignored rows).
            extra_token_features: Optional ``[B, L, H]`` feature tensor for encoder hook.
            output_hidden_states: Whether to return all encoder layer hidden states.

        Returns:
            Dictionary with ``lid_logits``, ``sent_logits``, ``lid_loss``, ``sent_loss``,
            ``last_hidden_state``, and ``attention_mask``.
        """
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

        if task in {"lid", "both"}:
            lid_out = self.lid_head(sequence_output, labels=lid_labels)
            lid_logits = lid_out["logits"]
            lid_loss = lid_out["loss"]

        if task in {"sent", "both"}:
            sent_out = self.sent_head(sequence_output, attention_mask, labels=sentiment_labels)
            sent_logits = sent_out["logits"]
            sent_loss = sent_out["loss"]

        result: Dict[str, Any] = {
            "lid_logits": lid_logits,
            "sent_logits": sent_logits,
            "lid_loss": lid_loss,
            "sent_loss": sent_loss,
            "last_hidden_state": sequence_output,
            "attention_mask": attention_mask,
        }
        if "hidden_states" in enc_out:
            result["hidden_states"] = enc_out["hidden_states"]
        return result

    def count_parameters(self) -> Dict[str, int]:
        """Return total and trainable parameter counts broken down by module."""
        def _count(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters() if p.requires_grad)

        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "shared_encoder": _count(self.shared_encoder),
            "lid_head": _count(self.lid_head),
            "sent_head": _count(self.sent_head),
        }

    def save_checkpoint(
        self,
        save_dir: Union[str, Path],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save model weights, architecture config, and metadata to ``save_dir``."""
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
        """Load a saved MultitaskModel checkpoint without re-downloading weights."""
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
                lid_dropout=cfg.get("lid_dropout", 0.1),
                sent_dropout=cfg.get("sent_dropout", 0.2),
                pooling=cfg.get("pooling", "mean"),
                ignore_index=cfg.get("ignore_index", -100),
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
