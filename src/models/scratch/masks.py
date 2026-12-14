"""Padding and causal masks. True means a position is allowed to attend."""
import torch

def make_padding_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    # [B, 1, 1, T] broadcast over heads and query positions
    return attention_mask.bool()[:, None, None, :]

def make_causal_mask(length: int, device=None) -> torch.Tensor:
    # [1, 1, T, T], lower triangular including the diagonal
    return torch.tril(torch.ones((length, length), dtype=torch.bool, device=device))[None, None, :, :]

def combine_masks(padding_mask: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
    return padding_mask & causal_mask
