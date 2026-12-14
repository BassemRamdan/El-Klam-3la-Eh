"""Token embeddings and sinusoidal positional encoding (implemented with tensor ops)."""
import math
import torch
from torch import nn

class TokenPositionEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int = 512, dropout: float = 0.1, padding_idx: int = 0):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("positional_encoding", pe.unsqueeze(0), persistent=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        length = input_ids.size(1)
        if length > self.positional_encoding.size(1):
            raise ValueError(f"Sequence length {length} exceeds max_len {self.positional_encoding.size(1)}")
        x = self.token_embedding(input_ids) * math.sqrt(self.token_embedding.embedding_dim)
        return self.dropout(x + self.positional_encoding[:, :length].to(dtype=x.dtype))
