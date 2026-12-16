# Member 4 (Model 3 — Multitask Learning) Technical Handoff & Execution Report

**Role:** Model 3 Lead · Shared-Encoder Joint Multitask Learning (Token-Level LID + Sentence Sentiment)  
**Repo Branch to Pull:** `main`  
**Shared Config:** [`configs/base.yaml`](../configs/base.yaml) (`seed = 42`, `backbone = xlm-roberta-base`)

---

## 1. What M1 Completed & Changed (100% Real Human Corpora)

All synthetic/GPT-generated corpora were removed. All data engineering, cleaning, normalization, splitting, vocabulary, and contract interfaces are complete on `main` and verified with **60 / 60 passing `pytest` tests** (`python -m pytest -v`).

### Key Fixes Applied in M1 That Directly Affect M4
1. **100% Real Human Public Gold Sentiment + Dialect Dataset (`sent_*.jsonl`):**
   - Integrated `arbml/ArSarcasm_v2` (**15,471** real Arabic tweets with gold `sentiment` AND gold `dialect`: `11,229` train / `1,248` val / `2,994` test; realistic TF-IDF sanity baseline: **62.09% accuracy / 0.5351 macro-F1**).
2. **100% Real Human Spoken CS + Real Arabizi/Franco LID (`lid_*.jsonl`):**
   - Built from `MagedSaeed/arabic-english-code-switching-text` (`9,952` train / `1,244` val / `1,245` test) + non-synthetic social-media Arabizi (`8,401` train / `510` val / `511` test + dedicated `lid_franco_test.jsonl`), totaling **`18,353` train / `1,754` val / `1,756` test**.
3. **Cleaned Dual-Label Self-Annotated Benchmark (`both_*.jsonl`):**
   - 254 clean dual-label rows (`177` train / `38` val / `39` test). Use **`both_val.jsonl` (38 rows)** as your joint validation set and **`both_test.jsonl` (39 rows)** for joint CS+Franco evaluation alongside `lid_test` / `sent_test`.
4. **Published Shared `BasePredictor` Contract:**
   - Implemented in `src/inference/base.py` so `MultitaskPredictor` plugs straight into M5's evaluator and live demo pipeline.

---

## 2. Exact Data Splits & Schemas Ready for M4

| Dataset File | Task (`task`) | Split Counts | How M4 Uses It |
|---|---|---|---|
| `data/processed/lid_{train,val,test}.jsonl` | `"lid"` | `18,353` / `1,754` / `1,756` | Real spoken AR–EN CS + real Arabizi LID training & eval (`AR=0, EN=1, OTHER_NE=2`). |
| `data/processed/lid_franco_test.jsonl` | `"lid"` | `511` | Held-out real Franco/Arabizi test benchmark. |
| `data/processed/sent_{train,val,test}.jsonl` | `"sent"` | `11,229` / `1,248` / `2,994` | `ArSarcasm_v2` real tweet gold sentiment + dialect (`Positive=0, Negative=1, Neutral=2`). |
| `data/processed/both_{train,val,test}.jsonl` | `"both"` | `177` / `38` / `39` | **Joint validation (`both_val`)** & joint CS+Franco test (both LID & Sentiment). |
| `data/stub/stub_50.jsonl` | `"both"` | `50` | Fast Phase-0 smoke/toy-batch tests |

### JSONL Fields per Record
- `id`, `text` (raw cleaned), `normalized_text`
- `tokens`, `lid_tags` (`AR`, `EN`, `OTHER_NE`) — from `text`
- `normalized_tokens`, `normalized_lid_tags` — from `normalized_text`
- `sentiment`: `"Positive" | "Negative" | "Neutral"` (present on `sent` and `both` rows)
- `dialect`: dialect tag on `sent` and `both` rows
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
   - `collator.py`: task-aware collator + sampler handling disjoint `lid_train` (`18,353`) and `sent_train` (`11,229`) batches cleanly so each batch computes loss **only on its active task head** (and updates both heads on `"both"` batches if included).
2. **Smoke Test on `data/stub/stub_50.jsonl`:**
   - Write unit tests confirming that in a LID-only batch `sent_loss` does not receive gradients (`sentiment_task_mask` is all `False`) and vice versa.
3. **Run Single-Task Controls Inside Your Own Codebase:**
   - Train $\lambda_{\text{sent}} = 0$ (LID only) and $\lambda_{\text{lid}} = 0$ (Sentiment only) using the exact same trainer (`src/train/train_multitask.py`). This gives you immediate internal single-task baselines without blocking on M3.

### Phase 1 — Joint Training, Weighting & Sampling Sweep
1. **Combined Loss:**
   $$\mathcal{L}_{\text{total}} = \lambda_{\text{lid}} \cdot \mathcal{L}_{\text{lid}} + \lambda_{\text{sent}} \cdot \mathcal{L}_{\text{sent}}$$
2. **Balanced Size Ratio (`18,353` LID vs `11,229` Sentiment — ~1.6:1 ratio):**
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
     - Token-level F1 (`lid_test`, `lid_franco_test`, `both_test`)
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
