# Member 4 (Model 3 — Multitask Learning) Technical Handoff & Execution Report

**Role:** Model 3 Lead · Shared-Encoder Joint Multitask Learning (Token-Level LID + Sentence Sentiment)  
**Repo Branch to Pull:** `main` (commit `8e53114` or later)  
**Shared Config:** [`configs/base.yaml`](../configs/base.yaml) (`seed = 42`, `backbone = xlm-roberta-base`)

---

## 1. What M1 Completed & Changed (What You Are Building On)

All data engineering, cleaning, normalization, splitting, vocabulary, and contract interfaces are now complete on `main` and verified with **52 / 52 passing `pytest` tests** (`python -m pytest -v`).

### Key Fixes Applied in M1 That Directly Affect M4
1. **Added a Real Public Gold Sentiment Dataset (`sent_*.jsonl`):**
   - The original workbook (`2.Egyptian Tweets.xlsx`) had **no gold sentiment labels**.
   - M1 integrated `ehab215/egyptian_sentiment_analysis_dataset` (**5,820** clean Egyptian Arabic rows, 3 balanced classes: `Positive` 2,674 / `Negative` 2,271 / `Neutral` 875), achieving **89.86% accuracy / 0.8683 macro-F1** on TF-IDF sanity checks.
2. **Cleaned the Dual-Label Self-Annotated Benchmark (`both_*.jsonl`):**
   - Removed 46 corrupted `positivenegative` placeholder rows and 1 broken `'review'` header row from the original 250-row workbook.
   - Replaced them with **50 curated Arabic–English–Franco code-switching sentences**, producing **254 clean dual-label rows** (`task = "both"`).
   - Use **`both_val.jsonl` (38 rows)** as your **joint validation set** (evaluates both LID and Sentiment on the exact same mixed-language sentences) and **`both_test.jsonl` (39 rows)** for final joint evaluation alongside `lid_test` / `sent_test`.
3. **Eliminated Cross-Split Data Leakage (`lid_*.jsonl`):**
   - Removed 263 normalized duplicates between `MSA_TRAIN` and the external test sets (`MSA_TEST`, `EGY_TEST`). Zero overlap is enforced across all splits.
4. **Fixed Tokenization & Multi-Script Normalization:**
   - Franco/Arabizi tokens (`3ayez`, `7aga`, `gamda`, `gedan`) stay intact as single tokens tagged `AR` when tokenized, and normalize cleanly when `text_view="normalized"` is active.
   - URLs and `@mentions` are masked as `<URL>` / `<USER>` (`OTHER_NE`), while punctuation and emojis are preserved.
5. **Published Shared `BasePredictor` Contract:**
   - Implemented in `src/inference/base.py` so `MultitaskPredictor` plugs straight into M5's evaluator and live demo pipeline.

---

## 2. Exact Data Splits & Schemas Ready for M4

| Dataset File | Task (`task`) | Split Counts | How M4 Uses It |
|---|---|---|---|
| `data/processed/lid_{train,val,test}.jsonl` | `"lid"` | `78,748` / `9,843` / `9,844` | Main Arabic–English LID training & validation/test |
| `data/processed/lid_external_test.jsonl` | `"lid"` | `19,980` | External `MSA_TEST` + `EGY_TEST` benchmark |
| `data/processed/sent_{train,val,test}.jsonl` | `"sent"` | `4,655` / `582` / `582` | Public gold Egyptian sentiment training & eval |
| `data/processed/both_{train,val,test}.jsonl` | `"both"` | `177` / `38` / `39` | Dual-label CS+Franco joint validation (`both_val`) & test (`both_test`) |
| `data/stub/stub_50.jsonl` | `"both"` | `50` | Fast Phase-0 smoke/toy-batch tests |

### JSONL Fields per Record
- `id`, `text` (raw cleaned), `normalized_text`
- `tokens`, `lid_tags` (`AR`, `EN`, `OTHER_NE`) — from `text`
- `normalized_tokens`, `normalized_lid_tags` — from `normalized_text`
- `sentiment`: `"Positive" | "Negative" | "Neutral"` (present when `task` is `"sent"` or `"both"`)
- `task`: `"lid" | "sent" | "both"`

### Label IDs & Masks (`src/data/loaders.py`)
- `LID_IDS = {"AR": 0, "EN": 1, "OTHER_NE": 2}` (`ignore_index = -100`)
- `SENTIMENT_IDS = {"Positive": 0, "Negative": 1, "Neutral": 2}` (`ignore_index = -100`)
- `make_multitask_loaders(...)` returns `(lid_loader, sent_loader)` with `lid_task_mask` and `sentiment_task_mask`.

> **Important Implementation Note for M4 (`AutoTokenizer` vs `loaders.py`):**  
> `src/data/loaders.py` builds word/char integer IDs (`word_ids`, `char_ids`) using M1's vocabulary for Model 1 (M2) and quick inspection. Because **Model 3 uses `xlm-roberta-base` (`AutoModel` + `AutoTokenizer`)**, your custom `src/models/multitask/collator.py` should read the raw JSONL records (`read_jsonl` or `NLPTaskDataset`), pass `tokens` / `normalized_tokens` into `tokenizer(..., is_split_into_words=True, truncation=True, padding=True)`, and align `lid_tags` to subwords via `word_ids()` (first subword gets `0/1/2`; continuation subwords, special tokens, and non-LID rows get `-100`). Coordinate this exact `word_ids()` convention with **M3** so both models are 100% comparable.

---

## 3. Step-by-Step Plan: How M4 Should Proceed

### Phase 0 — Architecture, Collator & Single-Task Controls (Start Immediately, No Waiting!)
1. **Build `src/models/multitask/` modules:**
   - `shared_encoder.py`: wraps `AutoModel.from_pretrained(backbone)` from `configs/base.yaml` (`xlm-roberta-base`). Expose an optional `extra_token_features` hook (off by default) so M5 can run character-feature ablations later if needed.
   - `heads.py`:
     - **LID Head:** token-level linear classifier (`hidden_size -> 3`) over encoder sequence outputs (`ignore_index=-100`).
     - **Sentiment Head:** sentence pooling (`<s>` CLS vector or attention-masked mean pooling) into a compact MLP (`hidden_size -> hidden_size//2 -> 3`, with dropout).
   - `multitask_model.py`: combines shared encoder + both heads and returns `lid_logits`, `sent_logits`, `lid_loss`, `sent_loss`.
   - `collator.py`: task-aware collator + sampler handling disjoint `lid_train` (`78,748`) and `sent_train` (`4,655`) batches cleanly so each batch computes loss **only on its active task head** (and updates both heads on `"both"` batches if included).
2. **Smoke Test on `data/stub/stub_50.jsonl`:**
   - Write unit tests confirming that in a LID-only batch `sent_loss` does not receive gradients (`sentiment_task_mask` is all `False`) and vice versa.
3. **Run Single-Task Controls Inside Your Own Codebase:**
   - Train $\lambda_{\text{sent}} = 0$ (LID only) and $\lambda_{\text{lid}} = 0$ (Sentiment only) using the exact same trainer (`src/train/train_multitask.py`). This gives you immediate internal single-task baselines without blocking on M3.

### Phase 1 — Joint Training, Weighting & Sampling Sweep
1. **Combined Loss:**
   $$\mathcal{L}_{\text{total}} = \lambda_{\text{lid}} \cdot \mathcal{L}_{\text{lid}} + \lambda_{\text{sent}} \cdot \mathcal{L}_{\text{sent}}$$
2. **Notice the Corpus Size Imbalance (`78,748` LID vs `4,655` Sentiment — ~17:1 ratio!):**
   - If you sample uniformly without balancing, the encoder will see 17× more LID batches than sentiment batches and sentiment will underfit.
   - Run and log your required **weighting & sampling study** in `outputs/multitask/weighting_search.csv`:
     - **Fixed loss weights** $\lambda_{\text{lid}}, \lambda_{\text{sent}}$ (e.g., `(1.0, 1.0)`, `(0.5, 1.0)`, `(1.0, 2.0)`)
     - **Sampling temperature / proportional vs. balanced alternating sampling** (e.g., 1:1 batch alternation vs. $p_i \propto N_i^\alpha$ with $\alpha \in \{0.5, 0.7\}$)
     - **Homoscedastic uncertainty weighting** (learned $\log \sigma_{\text{lid}}^2, \log \sigma_{\text{sent}}^2$ parameters)
3. **Early Stopping & Checkpointing:**
   - Monitor validation metrics every epoch on `lid_val`, `sent_val`, and joint `both_val`.
   - Select the best checkpoint using $\frac{1}{2}(\text{Token-F1}_{\text{LID}} + \text{Macro-F1}_{\text{Sent}})$ and save `outputs/multitask/loss_curves.png` (Total, LID, and Sentiment curves).

### Phase 2 — Benchmark Against M3 & Export Predictor for M5
1. **Multitask vs. Separate Comparison (`outputs/multitask/comparison_vs_separate.csv`):**
   - Compare (a) your single-task controls, (b) M3's separate XLM-R LID + Sentiment models, and (c) your best joint Multitask model using **identical `seed=42`, `xlm-roberta-base`, and splits** across:
     - Token-level F1 (`lid_test`, `lid_external_test`, `both_test`)
     - Sentiment Macro-F1 (`sent_test`, `both_test`)
     - Total trainable parameter count (1 shared encoder vs. 2 separate encoders)
     - Training time & inference latency
     - Analysis of positive/negative task transfer.
2. **Implement `MultitaskPredictor` (`src/inference/mt_predictor.py`):**
   - Inherit from `src.inference.base.BasePredictor` and return `PredictionResult`.
   - Export standardized predictions to `predictions/mt_lid_{val,test}.jsonl` and `predictions/mt_sent_{val,test}.jsonl` in the exact format M5's evaluator consumes.
3. **Document Design Notes (`docs/multitask_design.md`):**
   - Explain pooling choice (`<s>` vs. mean), task-aware batching strategy, and transfer findings (also feeds directly into Report §4, §5, and §7).

---

## 4. Deliverables Checklist for M4

- [ ] `src/models/multitask/{shared_encoder,heads,multitask_model,collator}.py`
- [ ] `src/train/train_multitask.py` & `configs/multitask.yaml`
- [ ] `outputs/multitask/loss_curves.png` & `outputs/multitask/weighting_search.csv`
- [ ] `outputs/multitask/comparison_vs_separate.csv`
- [ ] `predictions/mt_{lid,sent}_{val,test}.jsonl` & `src/inference/mt_predictor.py`
- [ ] `docs/multitask_design.md` & best checkpoint saved (plus HF Hub upload)
