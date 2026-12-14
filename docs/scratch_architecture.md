# M2 — From-scratch Transformer (Model 1)

## Scope
This implementation is the Member 2 handoff: a PyTorch Transformer encoder for word-level language identification (AR, EN, OTHER_NE). The decoder is also implemented and shape-tested as required by the handoff, although token tagging uses the encoder only. No pretrained Transformer architecture or forbidden PyTorch Transformer module is used.

## Data contract
`src.data.loaders.make_loader(..., task="lid")` supplies `word_ids [B,T]`, `attention_mask [B,T]` (True for real tokens), and `lid_ids [B,T]` (padding labels are -100). Word vocabulary has PAD=0 and UNK=1. The criterion uses `CrossEntropyLoss(ignore_index=-100)`.

## Encoder flow and dimensions
1. **Scaled embedding:** `Embedding(V,d) * sqrt(d)` gives `[B,T,d]`.
2. **Sinusoidal positional encoding:** adds a fixed position vector to each token. For position `pos` and channel pair `2i,2i+1`, PE uses `sin(pos / 10000^(2i/d))` and `cos(pos / 10000^(2i/d))`.
3. **Multi-head self-attention:** Q, K, V are linear projections. Each is reshaped `[B,T,d] -> [B,H,T,d_k]`, where `d_k=d/H`.
4. **Scaled dot-product attention:** `softmax(QK^T / sqrt(d_k))V`. Division by `sqrt(d_k)` keeps dot-product magnitudes controlled as the head dimension grows, reducing softmax saturation and tiny gradients.
5. **Padding mask:** invalid key positions are filled with the dtype's minimum value before softmax and their weights are explicitly set to exactly zero afterwards.
6. **Residual + LayerNorm:** attention output is added to the input then normalized.
7. **Position-wise FFN:** `Linear(d,d_ff) -> GELU -> Dropout -> Linear(d_ff,d)` followed by another residual + LayerNorm.
8. **Tagging head:** `Linear(d,3)` produces one set of logits per token `[B,T,3]`.

## Decoder
The decoder contains causal masked self-attention, encoder-decoder cross-attention, FFN, residual connections and LayerNorm. `make_causal_mask` is lower triangular so a target position cannot attend to future positions. It is implemented and tested but is not needed for encoder-only LID.

## Training
Run `python -m src.train.train_scratch`. Training uses AdamW, linear warm-up/decay, gradient clipping, validation macro token-F1 and early stopping. `--limit-train 32` is a quick pipeline smoke run; the full required 32-example memorization check is also represented in `tests/test_scratch_components.py`. Training artifacts are written to `checkpoints/` and `outputs/scratch/`.

## Ablations and limitations
Use `--text-view raw` versus `--text-view normalized` to compare Franco/Arabic normalization. The `extra_token_features` argument is a documented optional `[B,T,d_model]` hook for a future character feature encoder; it is off by default. The M1 loader currently exposes character IDs as a flattened per-sentence sequence `[B,C]`, not aligned per-token character tensors, so this implementation does not claim a completed character-level ablation. Gold LID tags in the supplied processed data include regex-derived/synthetic labels; interpret scores with that annotation limitation in mind.

## Reproducibility
Seed defaults to 42. Config: `configs/scratch.yaml`. Run tests with `python -m pytest -v`.
