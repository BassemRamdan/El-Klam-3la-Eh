# Model 3 — Joint Multitask Learning Architecture & Notes

## 1. Shared-Encoder Design
- **Backbone:** `aubmindlab/bert-large-arabertv02-twitter` (24 layers, hidden size `1024`, embeddings + bottom 8 layers frozen -> `204,333,323` trainable parameters out of `371.2M` total) via `src/models/multitask/shared_encoder.py` (`configs/base.yaml`, `seed=42`).
- **Task Heads (`src/models/multitask/heads.py`):**
  - **LIDHead:** Token-level linear classifier (`1024 -> 3`, `AR / EN / OTHER_NE`) over contextual token states with first-subword alignment and `ignore_index=-100` on continuation subwords and special tokens.
  - **SentimentHead:** Attention-masked `cls_mean` concatenation pooling (`2048`-dim) followed by MLP `2048 -> 512 -> 256 -> 128 -> 3` with ReLU, dropout (`0.3`), smoothed inverse-frequency class weights (`power=0.15`), and `label_smoothing=0.05`.
  - **DialectHead:** Auxiliary 5-class dialect classifier (`msa`, `egypt`, `gulf`, `levant`, `magreb`; `lambda_dialect=0.35`) conditioning the shared encoder on Arabic regional variation during sentiment steps.
- **Strict Gradient Isolation (`src/models/multitask/multitask_model.py`):** When a batch has `task="lid"`, only `lid_head` runs; when `task="sent"`, only `sent_head` runs. Disjoint datasets (`lid_train` and `sent_train`) never corrupt inactive head parameters.

## 2. Task-Aware Batching & Loss Balancing
- `TaskAwareBatchSampler` supports `proportional`, `temperature` ($p_i \propto N_i^\alpha$), `alternating`, and `fixed_ratio` sampling across disjoint `lid_train` (18,353) and `sent_train` (11,229) corpora.
- `train_multitask.py` supports single-task controls (`lid_only`, `sent_only`) and joint weighting (`fixed`, `proportional`, and Kendall et al. homoscedastic `uncertainty`).

## 3. Fixes Applied Over Initial Team Upload
1. Moved `collator.py`, `heads.py`, `multitask_model.py`, `shared_encoder.py` from `src/models/` into `src/models/multitask/` with `__init__.py` to fix `ModuleNotFoundError`.
2. Added missing `configs/multitask.yaml`, `tests/test_multitask.py`, and this design doc.
3. Fixed FP16 `GradScaler` / `scheduler.step()` order in `src/train/train_multitask.py` so LR steps are not skipped on overflow.
4. Fixed validation `combined_score` checkpoint selection to use full `lid_val` (1,754) + `sent_val` (1,248) rather than only the 38-row `both_val` split, while still logging joint `both_val` metrics.
5. Extended `src/inference/mt_predictor.py` export to also cover `mt_lid_franco_test.jsonl`, `mt_lid_both_test.jsonl`, and `mt_sent_both_test.jsonl`.
