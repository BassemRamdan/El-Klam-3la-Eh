"""Task-specific classification heads for Token-Level LID, Sentence-Level Sentiment, and Auxiliary Dialect."""

from typing import List, Optional

import torch
import torch.nn as nn


def _pool_sequence(hidden_states: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    """Pool ``[B, L, H]`` encoder representations using 'cls', 'mean', or 'cls_mean'."""
    if pooling == "cls":
        return hidden_states[:, 0, :]

    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    mean_pooled = summed / counts

    if pooling == "mean":
        return mean_pooled
    if pooling == "cls_mean":
        return torch.cat([hidden_states[:, 0, :], mean_pooled], dim=-1)
    raise ValueError(f"Unsupported pooling='{pooling}'; expected 'cls', 'mean', or 'cls_mean'.")


class LIDHead(nn.Module):
    """Token-level Language Identification (LID) head for 3 classes: AR, EN, OTHER_NE."""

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
        logits = self.classifier(self.dropout(hidden_states))
        loss = None
        if labels is not None:
            if (labels != self.ignore_index).any():
                loss = self.loss_fn(logits.view(-1, self.num_labels), labels.view(-1))
            else:
                loss = logits.sum() * 0.0
        return {"logits": logits, "loss": loss}


class SentimentHead(nn.Module):
    """Sentence-level Sentiment head for 3 classes with optional CLS+Mean pooling, class weights & label smoothing."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean",
        ignore_index: int = -100,
        class_weights: Optional[List[float]] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if pooling not in {"cls", "mean", "cls_mean"}:
            raise ValueError(f"Unsupported pooling='{pooling}'; expected 'cls', 'mean', or 'cls_mean'.")
        self.num_labels = num_labels
        self.pooling = pooling
        self.ignore_index = ignore_index
        in_dim = hidden_size * 2 if pooling == "cls_mean" else hidden_size

        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_labels),
        )
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.loss_fn = nn.CrossEntropyLoss(
            weight=weight_tensor,
            ignore_index=ignore_index,
            label_smoothing=float(label_smoothing),
        )

    def pool(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return _pool_sequence(hidden_states, attention_mask, self.pooling)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        pooled = self.pool(hidden_states, attention_mask)
        logits = self.mlp(pooled)
        loss = None
        if labels is not None:
            if (labels != self.ignore_index).any():
                loss = self.loss_fn(logits, labels)
            else:
                loss = logits.sum() * 0.0
        return {"logits": logits, "loss": loss}


class DialectHead(nn.Module):
    """Auxiliary dialect classification head (msa, egypt, gulf, levant, magreb) for shared encoder conditioning."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_labels: int = 5,
        dropout: float = 0.2,
        pooling: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        if pooling not in {"cls", "mean", "cls_mean"}:
            raise ValueError(f"Unsupported pooling='{pooling}'; expected 'cls', 'mean', or 'cls_mean'.")
        self.num_labels = num_labels
        self.pooling = pooling
        self.ignore_index = ignore_index
        in_dim = hidden_size * 2 if pooling == "cls_mean" else hidden_size

        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels),
        )
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        pooled = _pool_sequence(hidden_states, attention_mask, self.pooling)
        logits = self.mlp(pooled)
        loss = None
        if labels is not None and (labels != self.ignore_index).any():
            loss = self.loss_fn(logits, labels)
        return {"logits": logits, "loss": loss}
