"""Task-specific classification heads for Token-Level LID and Sentence-Level Sentiment."""

from typing import Optional

import torch
import torch.nn as nn


class LIDHead(nn.Module):
    """Token-level Language Identification (LID) head for 3 classes: AR, EN, OTHER_NE.

    Expects first-subword aligned labels where continuation subwords, special tokens,
    padding, and non-LID rows are masked with ``ignore_index = -100``.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 3,
        dropout: float = 0.1,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.num_labels = num_labels
        self.ignore_index = ignore_index
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """Compute token-level logits and optional CrossEntropy loss.

        Args:
            hidden_states: Encoder representations of shape ``[B, L, H]``.
            labels: Optional token labels of shape ``[B, L]`` with ``-100`` for ignored positions.

        Returns:
            Dictionary with ``logits`` (``[B, L, num_labels]``) and ``loss`` (scalar or ``None``).
        """
        logits = self.classifier(self.dropout(hidden_states))
        loss = None
        if labels is not None:
            # Only compute loss if there is at least one non-ignored token
            if (labels != self.ignore_index).any():
                loss = self.loss_fn(logits.view(-1, self.num_labels), labels.view(-1))
            else:
                loss = logits.sum() * 0.0
        return {"logits": logits, "loss": loss}


class SentimentHead(nn.Module):
    """Sentence-level Sentiment head for 3 classes: Positive, Negative, Neutral.

    Pools token representations via ``cls`` (position 0) or attention-masked ``mean``
    pooling, then applies the required MLP: ``768 -> 512 -> 256 -> 128 -> 3`` with
    ReLU activations and configurable dropout.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        if pooling not in {"cls", "mean"}:
            raise ValueError(f"Unsupported pooling='{pooling}'; expected 'cls' or 'mean'.")
        self.num_labels = num_labels
        self.pooling = pooling
        self.ignore_index = ignore_index

        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_labels),
        )
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def pool(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, L, H]`` token states into ``[B, H]`` sentence representations."""
        if self.pooling == "cls":
            return hidden_states[:, 0, :]

        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """Compute sentence-level logits and optional CrossEntropy loss.

        Args:
            hidden_states: Encoder representations of shape ``[B, L, H]``.
            attention_mask: Binary attention mask of shape ``[B, L]``.
            labels: Optional sentence labels of shape ``[B]`` with ``-100`` for ignored rows.

        Returns:
            Dictionary with ``logits`` (``[B, num_labels]``) and ``loss`` (scalar or ``None``).
        """
        pooled = self.pool(hidden_states, attention_mask)
        logits = self.mlp(pooled)
        loss = None
        if labels is not None:
            if (labels != self.ignore_index).any():
                loss = self.loss_fn(logits, labels)
            else:
                loss = logits.sum() * 0.0
        return {"logits": logits, "loss": loss}
