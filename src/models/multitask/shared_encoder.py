"""Shared pretrained encoder wrapper for Model 3 (Joint Multitask Learning)."""

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import yaml
from transformers import AutoConfig, AutoModel


def load_base_backbone(base_config_path: Union[str, Path] = "configs/base.yaml") -> str:
    """Read the canonical backbone name from configs/base.yaml."""
    path = Path(base_config_path)
    if not path.exists():
        return "xlm-roberta-base"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return str(cfg.get("backbone", "xlm-roberta-base"))


class SharedEncoder(nn.Module):
    """Wraps a HuggingFace AutoModel backbone as a shared encoder for multitask learning.

    Preserves attention masks and contextual hidden states, and exposes an optional
    ``extra_token_features`` hook (disabled by default) for downstream feature ablations.
    """

    def __init__(
        self,
        backbone: Optional[str] = None,
        pretrained: bool = True,
        config_override: Optional[AutoConfig] = None,
        base_config_path: Union[str, Path] = "configs/base.yaml",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone or load_base_backbone(base_config_path)

        if config_override is not None:
            self.config = config_override
            self.encoder = AutoModel.from_config(config_override)
        elif pretrained:
            try:
                self.encoder = AutoModel.from_pretrained(self.backbone_name, local_files_only=True)
            except Exception:
                self.encoder = AutoModel.from_pretrained(self.backbone_name)
            self.config = self.encoder.config
        else:
            self.config = AutoConfig.from_pretrained(self.backbone_name)
            self.encoder = AutoModel.from_config(self.config)

        self.hidden_size: int = int(self.config.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        extra_token_features: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
    ) -> dict:
        """Encode token IDs into contextual hidden states.

        Args:
            input_ids: Tensor of shape ``[B, L]``.
            attention_mask: Tensor of shape ``[B, L]`` (1 for valid tokens, 0 for padding).
            extra_token_features: Optional tensor of shape ``[B, L, hidden_size]`` added
                to encoder outputs if provided.
            output_hidden_states: Whether to return all intermediate layer hidden states.

        Returns:
            Dictionary with ``last_hidden_state`` (``[B, L, H]``), ``attention_mask``
            (``[B, L]``), and optionally ``hidden_states``.
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        sequence_output = outputs.last_hidden_state
        if extra_token_features is not None:
            sequence_output = sequence_output + extra_token_features

        result = {
            "last_hidden_state": sequence_output,
            "attention_mask": attention_mask,
        }
        if output_hidden_states and getattr(outputs, "hidden_states", None) is not None:
            result["hidden_states"] = outputs.hidden_states
        return result
