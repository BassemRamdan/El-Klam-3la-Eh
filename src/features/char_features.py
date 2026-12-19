"""Per-word Character CNN extractor producing [B, T, d_model] tensors for extra_token_features hooks."""

from typing import Dict, List

import torch
import torch.nn as nn


def encode_batch_word_chars(
    tokens_batch: List[List[str]],
    char_vocab: Dict[str, int],
    max_seq_len: int,
    max_word_len: int = 16,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Encode batch of tokenized word lists into character ID tensor [B, T, W]."""
    b_size = len(tokens_batch)
    unk_id = char_vocab.get("<UNK>", 1)
    pad_id = char_vocab.get("<PAD>", 0)
    out = torch.full((b_size, max_seq_len, max_word_len), pad_id, dtype=torch.long)

    for i, tokens in enumerate(tokens_batch):
        for j, tok in enumerate(tokens[:max_seq_len]):
            for k, ch in enumerate(tok[:max_word_len]):
                out[i, j, k] = char_vocab.get(ch, unk_id)
    return out.to(device)


class WordCharCNN(nn.Module):
    """Multi-kernel 1D CNN over token characters projecting each word to d_model."""

    def __init__(
        self,
        char_vocab_size: int,
        char_emb_dim: int = 24,
        out_dim: int = 128,
        kernel_sizes: tuple = (2, 3, 4),
        num_filters: int = 32,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList(
            [nn.Conv1d(char_emb_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_filters * len(kernel_sizes), out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, char_word_ids: torch.Tensor) -> torch.Tensor:
        """Map [B, T, W] character IDs -> [B, T, out_dim] per-word morphological features."""
        b, t, w = char_word_ids.shape
        x = self.char_emb(char_word_ids.view(b * t, w)).transpose(1, 2)  # [B*T, E, W]
        pooled = [torch.relu(conv(x)).max(dim=-1).values for conv in self.convs]
        feats = torch.cat(pooled, dim=-1).view(b, t, -1)
        return self.proj(feats)
