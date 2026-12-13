# El-Klam-3la-Eh — Cross-Lingual Code-Switching Analyzer (Option 1)

NLP Final Project (Alexandria National University) implementing word-level Language Identification (`AR`, `EN`, `OTHER_NE`), multi-script normalization (Arabic script, Franco/Arabizi, transliterated English), and downstream Sentiment Analysis across three modeling approaches.

## Quickstart

```bash
pip install -r requirements.txt
pytest -v
```

To rebuild all processed splits, vocabularies, and EDA outputs from `data/raw/`:

```bash
python -m src.data.build_pipeline
python -m src.data.eda
```

## Project Structure

```text
configs/base.yaml               # Shared seed (42), backbone (xlm-roberta-base), label schemas
docs/                           # DATA_CONTRACT.md, DATASET_DECISION.md, ANNOTATION_GUIDELINES.md
src/
  data/                         # M1: cleaning, normalizer, tokenizer, dataset, loaders, build_pipeline, eda
  inference/base.py             # BasePredictor & PredictionResult interface (M2, M3, M4 -> M5)
data/
  raw/                          # Upstream raw corpora
  processed/                    # Standardized JSONL splits: lid_*, sent_*, both_*
  splits/                       # Fixed stratified split ID CSVs (seed 42)
  vocab/                        # word_vocabulary.txt, character_vocabulary.txt, unk_rate_report.json
  self_annotated/               # 254 clean dual-task sentences (sample.jsonl + sample_for_review.xlsx)
  stub/stub_50.jsonl            # Fast 50-sample Phase-0 test split
outputs/eda/                    # EDA summary JSON, sanity baselines, and distribution plots
notebooks/                      # 01_eda.ipynb, 02_normalization_experiments.ipynb
tests/                          # Unit and integrity tests (pytest)
```

## Ready-to-Use Interfaces for M2, M3, M4, and M5

### 1. Load Data (`M2`, `M3`, `M4`, `M5`)
```python
from src.data.loaders import make_loader, make_multitask_loaders

# M2 (From-scratch Transformer LID)
lid_train = make_loader(
    "data/processed/lid_train.jsonl",
    "data/vocab/word_vocabulary.txt",
    "data/vocab/character_vocabulary.txt",
    task="lid",
    text_view="normalized",  # or "raw" for M5 ablation
    batch_size=32,
    shuffle=True,
)

# M3 (Pretrained XLM-R Sentiment)
sent_train = make_loader(
    "data/processed/sent_train.jsonl",
    "data/vocab/word_vocabulary.txt",
    "data/vocab/character_vocabulary.txt",
    task="sent",
    batch_size=32,
    shuffle=True,
)

# M4 (Multitask paired loaders + dual-label validation)
mt_lid, mt_sent = make_multitask_loaders(
    "data/processed/lid_train.jsonl",
    "data/processed/sent_train.jsonl",
    "data/vocab/word_vocabulary.txt",
    "data/vocab/character_vocabulary.txt",
    batch_size=32,
)
both_val = make_loader(
    "data/processed/both_val.jsonl",
    "data/vocab/word_vocabulary.txt",
    "data/vocab/character_vocabulary.txt",
    task="both",
    batch_size=16,
)
```

### 2. Implement Shared Predictor Contract (`M2`, `M3`, `M4` → `M5`)
All model predictors inherit from `src.inference.base.BasePredictor` (`predict_tokens`, `predict_sentiment`, `predict`) and return `PredictionResult`.

## Member 2 — Scratch Transformer implementation

The hand-built encoder, decoder, attention, masks, feed-forward network, token tagger, training loop, and predictor adapter are in `src/models/scratch/`, `src/train/`, and `src/inference/scratch_predictor.py`. See [`docs/scratch_architecture.md`](docs/scratch_architecture.md).

```bash
python -m pytest -v
python -m src.train.train_scratch                 # full training
python -m src.train.train_scratch --limit-train 32 --epochs 8  # quick smoke run
python -m src.train.export_scratch_predictions    # after a checkpoint exists
```

For the normalization ablation, train once with the default `--text-view normalized` and again with `--text-view raw`; keep the same seed and hyperparameters. Character-level feature fusion remains an optional integration hook pending token-aligned character tensors from the data pipeline.
