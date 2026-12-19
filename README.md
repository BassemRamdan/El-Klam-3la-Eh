<div align="center">

# EL Klam 3la eh · الكلام على إيه

**Cross-Lingual Code-Switching Analyzer for Arabic, English & Franco-Arabizi (Option 1)**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.5%2B%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Next.js 15](https://img.shields.io/badge/Next.js-15%20App%20Router-131416?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![Tests](https://img.shields.io/badge/Pytest-69%20Passed-0B6E7D)](#5-setup-reproduction--testing)
[![Vercel Ready](https://img.shields.io/badge/Deploy-Vercel%20Ready-131416?logo=vercel&logoColor=white)](#deploying-the-web-app-on-vercel)

*Alexandria National University — NLP Final Project*

Word-level Language Identification (`AR` · `EN` · `OTHER_NE`), Multi-Script Normalization (`9,602`-entry Arabizi lexicon), Arabic & Code-Switched Sentiment Analysis with an Auxiliary Dialect Head, Controlled `2×2` & `3-Seed` Ablations, and a Live **Next.js + Groq LLM/RAG** Web Platform.

</div>

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw Social Text\nel movie كانت gamda!"] --> B["M1 Normalizer\n9,602-entry Arabizi + Script Cleaning"]
    B --> C["Model 1 · Scratch Transformer\n3.59M Pure PyTorch LID"]
    B --> D["Model 2 · Separate AraBERTv02-Large\n406.2M Trainable (LID + Sent)"]
    B --> E["Model 3 · Shared Multitask + Dialect Head\n204.3M Trainable (-49.7%)"]
    C & D & E --> F["Unified M5 Evaluation & FastAPI /analyze"]
    F --> G["Next.js / Vercel Studio + Groq RAG Agent"]
```

---

## 1. Datasets & Leakage-Free Data Contract

All training, validation, and evaluation sets use **100% real human social corpora** (zero GPT/synthetic text). Splits are strictly stratified with `seed = 42` and enforced by automated zero-overlap checks on normalized text in [`tests/test_pipeline_integrity.py`](tests/test_pipeline_integrity.py).

| Task | Human Source Corpora | Train | Val | Test | Special / Held-Out Split |
|---|---|---:|---:|---:|---|
| **Word-Level LID** | `MagedSaeed/arabic-english-code-switching-text` + non-synthetic `medievalo/arabizi-msa-transliteration` | `18,353` | `1,754` | `1,756` | `lid_franco_test.jsonl` (`511`) |
| **Sentiment + Dialect** | `arbml/ArSarcasm_v2` (`msa`, `egypt`, `gulf`, `levant`, `magreb`) | `11,229` | `1,248` | `2,994` | Official `ArSarcasm_v2` test split preserved |
| **Joint Dual-Task (`both`)** | 204 clean Egyptian tweets + 50 curated Arabic–English–Franco sentences | `177` | `38` | `39` | `stub_50.jsonl` (`50` Phase-0 overfit check) |

* **M1 Normalization (`src/data/normalizer.py`):** Maps Franco/Arabizi words via a `9,602`-entry lexicon and digit-to-Arabic rules (`2→ء`, `3→ع`, `5→خ`, `6→ط`, `7→ح`, `8→غ`, `9→ق`), converts transliterated English (`كومنت → comment`), normalizes Arabic orthography, and preserves negation cues and sentiment punctuation/emojis.
* **Data Documentation:** [`docs/DATASET_DECISION.md`](docs/DATASET_DECISION.md) · [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md) · [`docs/ANNOTATION_GUIDELINES.md`](docs/ANNOTATION_GUIDELINES.md).

---

## 2. Modeling Approaches & Experimental Results

All models consume identical JSONL splits from `data/processed/` (`seed = 42`), metrics are exported by [`src/evaluation/evaluate.py`](src/evaluation/evaluate.py) into [`outputs/comparison/model_comparison.csv`](outputs/comparison/model_comparison.csv).

| Model | Architecture | LID Test Acc / F1 | Franco Test Acc | Both Test LID F1 | Sent Val Acc / F1 | Sent Test Acc | Sent Test Macro-F1 (Weighted) | Trainable Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (M1)** | TF-IDF (`1–2` grams) + Logistic Regression | — | — | — | — | `62.09%` | `0.5351` | — |
| **Model 1 (M2)** | Hand-written PyTorch Transformer Encoder (`nn.Transformer*` forbidden) | `96.64%` / `0.9458` | `99.69%` (`0.7106` F1) | `0.7864` | — | — | — | `3,587,331` |
| **Model 2 (M3)** | Separate `aubmindlab/bert-large-arabertv02-twitter` LID + Sentiment (`CLS+Mean`, smoothed weights `p=0.15`, label smoothing `0.05`) | **`99.92%`** / **`0.9984`** | `99.84%` (`0.6664` F1\*) | **`1.0000`** | **`76.92%`** / **`0.7539`** | **`70.77%`** | **`0.6693`** (`0.7074`) | `406,233,094` |
| **Model 3 (M4)** | Shared `AraBERTv02-Large-Twitter` + LID + Sentiment + 5-Class `DialectHead` (`λ = 0.35`, task-pure batches) | `99.89%` / `0.9978` | `99.84%` (`0.6664` F1\*) | **`1.0000`** | — / `0.7462` | `70.24%` | `0.6681` (`0.7034`) | **`204,333,323`** (**-49.7%**) |

> \*`lid_franco_test` contains 4,257 tokens (only 7 `EN` tokens alongside `3,932 AR` and `318 OTHER_NE`), so unweighted 3-class Macro-F1 penalizes empty/7-token `EN` while token accuracy is `99.84%`.

### Key Findings (`outputs/ablations/`, `outputs/analysis/`, `outputs/hf/`)
1. **Multitask Efficiency & Dialect Transfer:** Sharing a single 24-layer `AraBERTv02-Large-Twitter` backbone (`371.2M` total params, embeddings + bottom 8 layers frozen) with an auxiliary 5-dialect head reduces trainable parameters by **49.7%** (`204.3M` vs `406.2M`), hits `1.0000` on `both_test` LID, boosts Gulf sentiment accuracy from `65.11%` to **`67.60%`** (`0.6629` vs `0.6403` F1), and preserves `70%+` Sentiment test accuracy (`220.8 samples/s` inference).
2. **`2×2` `WordCharCNN` Ablation & `3-Seed` Stability (`outputs/ablations/ablation_table.csv`):** Injecting per-word 1D character CNN features ([`src/features/char_features.py`](src/features/char_features.py)) into Model 1 raises 6-epoch LID Test Macro-F1 from `0.9197` (Raw) / `0.9238` (Normalized) to **`0.9918`** / **`0.9907`**. Three-seed stability (`42, 123, 777`) records `0.9232 ± 0.0013` on `lid_test`.
3. **Subword Fragmentation (`outputs/hf/tokenization_stats.csv`):** `aubmindlab/bert-large-arabertv02-twitter` splits only `23.16%` of Arabic script words (`1.274` subwords/word) compared to `58.55%` (`1.999` subwords/word) for `bert-base-multilingual-cased`, while M1 normalization lowers Franco subword splitting from `100.0%` (`4.483`) to `80.78%` (`4.029`).
4. **Domain Shift & Early Stopping:** Upgrading from generic `xlm-roberta-base` (`59.78%`) and `xlm-roberta-large` (`64.96%` test / `74.04%` val) to Arabic-Twitter-pretrained `aubmindlab/bert-large-arabertv02-twitter` lifted Sentiment Test Accuracy to **`70.77%`** (`+13.4` Macro-F1 points over TF-IDF `0.5351`). Official `ArSarcasm_v2/test` skews heavily Negative & sarcastic (`55.9%` Negative) relative to `train/val` (`45.8%` Neutral), explaining the `76.92%` val vs `70.77%` test gap.

---

## 3. Interactive Web Platform & Groq LLM + RAG Agent (`web/`)

The [`web/`](web/) Next.js 15 / Tailwind application provides:
* **Live Code-Switching Studio (`#demo`):** Compare Model 1, Model 2, and Model 3 token-by-token (`AR` / `EN` / `OTHER_NE`), inspect M1 normalization diffs (`3ayez → عايز`, `gamda → جامدة`), or upload `.txt`/`.csv` batches. Automatically connects to local/remote PyTorch checkpoints via `INFERENCE_API_URL`, or falls back seamlessly to the Vercel serverless engine.
* **Interactive Research Workbench (`#eda`, `#models`, `#evaluation`):** Custom SVG charts for dataset balance, switch-point frequency, loss curves, `WordCharCNN` ablations, subword fragmentation, dialect accuracy, confusion matrices, and qualitative explorer.
* **Bonus 5.2 · Multi-Turn Groq LLM + RAG Agent (`#docs`):** Grounded over a 13-section bilingual BM25 project knowledge base (`web/src/lib/ragEngine.ts`) using Groq (`openai/gpt-oss-120b` with fallback + RTL/LTR bidi Markdown formatting in `AgentMarkdown.tsx`), strict inline citations, and an anti-hallucination refusal guardrail for out-of-scope questions.

---

## 4. Repository Layout & Notebooks

```text
configs/                    # base.yaml, scratch.yaml, hf_pretrained.yaml, multitask.yaml
docs/                       # Dataset decisions, schema contract, annotation rules, M2/M4 design docs
notebooks/                  # 5 executed pipeline notebooks:
                            #   M1_Data_Engineering_Pipeline.ipynb
                            #   M2_Scratch_Transformer_LID.ipynb
                            #   M3_Pretrained_XLMR.ipynb
                            #   M4_Multitask.ipynb
                            #   M5_Evaluation_Ablations.ipynb
src/
  data/                     # M1 cleaning, normalizer (+ arabizi_lexicon.json), tokenizer, dataset, loaders, eda
  models/
    scratch/                # M2 pure PyTorch Transformer (no nn.Transformer* or nn.MultiheadAttention)
    pretrained/             # M3 HFTokenTagger & HFSentimentClassifier + word_ids alignment
    multitask/              # M4 SharedEncoder, LIDHead, SentimentHead, DialectHead, TaskAwareBatchSampler
  features/char_features.py # M5 WordCharCNN extra_token_features hook
  train/                    # train_scratch.py, hp_search_scratch.py, train_hf.py, train_multitask.py
  inference/                # base.py, scratch_predictor.py, hf_predictor.py, mt_predictor.py, pipeline.py, api_server.py
  evaluation/               # metrics.py, confusion.py, run_ablations.py, evaluate.py
outputs/                    # eda/, scratch/, hf/, multitask/, ablations/, analysis/, comparison/
predictions/                # Standardized JSONL exports for Models 1, 2, and 3
tests/                      # 69 automated pytest unit, leakage, AST, and contract tests
web/                        # Next.js 15 / Vercel dashboard, serverless analyzer, and Groq RAG agent
```

> **Note on Large Checkpoints & Secrets:** Multi-gigabyte `checkpoints/hf_*/` and `checkpoints/multitask_*/` weights, raw source datasets (`data/raw/`), and `.env` / `web/.env.local` files are intentionally excluded via [`.gitignore`](.gitignore) so the repository stays clean and pushable to GitHub. Running the reproduction commands below regenerates all checkpoints on any CUDA GPU (`>= 8 GB` VRAM).

---

## 5. Setup, Reproduction & Testing

### Python Environment & Automated Verification
```bash
pip install -r requirements.txt
python -B -m pytest -p no:cacheprovider -v
# -> 69 passed
```

### Reproduce Full Training & Evaluation Pipeline (`seed = 42`)
```bash
# M1: Build splits, vocabularies, and EDA (requires data/raw/ or HF download)
python -m src.data.build_pipeline
python -m src.data.eda

# M2: From-scratch PyTorch Transformer LID
python -m src.train.train_scratch
python -m src.train.export_scratch_predictions

# M3: Separate AraBERTv02-Large-Twitter LID & Sentiment + Subword Study
python -m src.train.train_hf --config configs/hf_pretrained.yaml --task all
python -m src.inference.hf_predictor --export

# M4: Joint Multitask AraBERTv02-Large-Twitter + Dialect Auxiliary Head
python -m src.train.train_multitask --config configs/multitask.yaml --mode joint
python -m src.inference.mt_predictor --checkpoint-dir checkpoints/multitask_best --export

# M5: 2x2 Ablations, Unified Evaluation, Confusion Matrices & Web Dashboard JSON
python -m src.evaluation.run_ablations
python -m src.evaluation.evaluate
python -m src.inference.pipeline --text "el movie كانت gamda gedan بصراحة!"
```

### Run Web Dashboard & PyTorch API Locally
1. Copy `.env.example` → `.env` (and optionally `web/.env.local.example` → `web/.env.local`) and set `GROQ_API_KEY` for the Bonus 5.2 agent (`GROQ_MODEL=openai/gpt-oss-120b`).
2. Optionally launch the real 3-model PyTorch API server (`http://127.0.0.1:8000`):
   ```bash
   python -m src.inference.api_server
   ```
3. Launch the Next.js frontend (`http://localhost:3000`):
   ```bash
   cd web
   npm install
   npm run build
   # Optional on Linux/macOS: INFERENCE_API_URL=http://127.0.0.1:8000 npm run start
   npm run dev
   ```

### Deploying the Web App on Vercel
1. Import this repository in Vercel and set **Root Directory** to `web`.
2. Add optional environment variables in Vercel Project Settings:
   * `GROQ_API_KEY` & `GROQ_MODEL=openai/gpt-oss-120b` (enables live Groq LLM + RAG synthesis; falls back gracefully to grounded extractive BM25 without a key).
   * `INFERENCE_API_URL` (optional public FastAPI URL for GPU inference; falls back automatically to the built-in serverless analyzer).

---

## 6. Team Contributions & Academic Integrity Disclosure

| Role | Member | Scope & Owned Deliverables |
|---|---|---|
| **M1 · Data Engineering Lead** | **Haitham Mohamed Nour** | Curated 100% human corpora (`MagedSaeed`, real `Arabizi`, `ArSarcasm_v2`), self-annotated bilingual benchmark, multi-script normalizer (`9,602`-entry lexicon), stratified zero-leakage splits, EDA, vocabularies, and `DataLoader` API (`src/data/`). |
| **M2 · Model 1 (Scratch) Lead** | **Omar Hatem** | Hand-coded pure PyTorch Transformer (`src/models/scratch/` without `nn.Transformer*`), Phase-0 stub overfit check, HP search, GPU training, and `ScratchPredictor`. |
| **M3 · Model 2 (Pretrained) Lead** | **Khaled Erfan** | Separate fine-tuned `AraBERTv02-Large-Twitter` LID & Sentiment models (`src/models/pretrained/`, `src/train/train_hf.py`), Arabic/Franco subword fragmentation study vs `mBERT`, and `HFPredictor`. |
| **M4 · Model 3 (Multitask) Lead** | **Bassem Ramdan** | Shared-encoder Joint Multitask + 5-Class `DialectHead` architecture (`src/models/multitask/`), task-aware batch sampler, gradient isolation, joint training optimization (`train_multitask.py`), and `MultitaskPredictor`. |
| **M5 · Ablations, Eval & Web App** | **Adham Eid** | 1D `WordCharCNN` feature extraction (`src/features/char_features.py`), controlled `2×2` & `3-seed` ablation experiments, unified evaluation & switch/script/dialect error analysis (`src/evaluation/`), side-by-side inference pipeline, and the `EL Klam 3la eh` Next.js/Vercel web platform + Groq RAG Agent (`web/`). |

### AI-Assisted Work Disclosure
Generative AI coding assistants were used during development strictly as engineering aids for code refactoring, unit-test scaffolding, notebook cleanup, and Next.js frontend UI structuring. Every dataset selection, normalization rule, Transformer restriction (`no nn.Transformer`), training configuration, benchmark run, and `69`-test verification reported in this repository was directly executed and verified by the team.
