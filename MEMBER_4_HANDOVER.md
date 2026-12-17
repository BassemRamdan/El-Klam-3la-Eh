# Member 4 (Model 3 — Joint Multitask Learning) Handover & Execution Guide

**Role:** Member 4 — Model 3: Joint Multitask Learning (`SharedEncoder` + LID Head + Sentiment Head)  
**Backbone:** `xlm-roberta-base` (`configs/base.yaml`, `seed = 42`)

---

## A. Implementation Summary

### Files Created
| File | Purpose |
|---|---|
| `src/models/multitask/__init__.py` | Package exports for Model 3 modules. |
| `src/models/multitask/shared_encoder.py` | `SharedEncoder` wrapping `AutoModel` from `configs/base.yaml` (`xlm-roberta-base`), preserving attention masks & hidden states. |
| `src/models/multitask/heads.py` | `LIDHead` (`768 -> 3` with `-100` masking) and `SentimentHead` (`cls`/`mean` pooling + MLP `768 -> 512 -> 256 -> 128 -> 3` with ReLU & dropout). |
| `src/models/multitask/multitask_model.py` | `MultitaskModel` combining one `SharedEncoder` and both heads with strict gradient isolation per task, parameter counting, and checkpoint save/load. |
| `src/models/multitask/collator.py` | `MultitaskRawDataset`, `MultitaskCollator` (subword alignment via `word_ids()` + `-100` masking), and `TaskAwareBatchSampler` (`proportional`, `temperature`, `alternating`, `fixed_ratio`). |
| `configs/multitask.yaml` | Full training, model, weighting, sampling, mixed-precision, and path configuration. |
| `src/train/train_multitask.py` | Complete training, single-task ablations, 3-strategy sweep, joint validation early stopping, resumable checkpointing, and CSV/PNG artifact generation. |
| `src/inference/mt_predictor.py` | `MultitaskPredictor(BasePredictor)` supporting `predict_tokens`, `predict_sentiment`, `predict`, and JSONL export (`predictions/mt_{lid,sent}_{val,test}.jsonl`). |
| `docs/multitask_design.md` | Technical documentation of architecture, data flow, gradient isolation, losses, and reproducibility. |
| `tests/test_multitask.py` | Unit and integration tests covering encoder, heads, collator, gradient isolation, losses, checkpointing, and M5 `BasePredictor` contract. |
| `MEMBER_4_HANDOVER.md` | This handover and Google Colab execution guide. |

No existing files from M1, M2, M3, or M5 were overwritten.

---

## B. Local Environment Setup (Windows 11 — Verification & Smoke Tests Only)

> **Note:** Your local machine (Intel Core i5, 8 GB RAM, integrated Iris Xe) should only be used for unit tests and tiny-model smoke tests. Run full `xlm-roberta-base` training on **Google Colab GPU**.

```powershell
# Using Python 3.11 (where torch & transformers are installed)
C:\Users\khale\AppData\Local\Programs\Python\Python311\python.exe -m pip install -r requirements.txt
C:\Users\khale\AppData\Local\Programs\Python\Python311\python.exe -m unittest tests/test_multitask.py -v
```

---

## C. Google Colab Execution Guide (Step-by-Step Notebook Cells)

### Step 1–2: Open Google Colab & Select GPU Runtime
1. Open [Google Colab](https://colab.research.google.com/).
2. Go to **Runtime → Change runtime type → Hardware accelerator: T4 GPU** (or A100/L4) → **Save**.

### Step 3: Clone or Upload the Project Repository
```python
# Cell 1: Clone repo (or upload zip and unzip)
!git clone <YOUR_REPO_URL> El-Klam-3la-Eh
%cd El-Klam-3la-Eh
```

### Step 4: Install Dependencies
```python
# Cell 2: Install requirements
!pip install -q -r requirements.txt
```

### Step 5: Mount Google Drive (Recommended for Saving Checkpoints)
```python
# Cell 3: Mount Google Drive so checkpoints survive Colab disconnects
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p "/content/drive/MyDrive/El-Klam-3la-Eh/checkpoints"
!mkdir -p "/content/drive/MyDrive/El-Klam-3la-Eh/outputs/multitask"
```

### Step 6: Verify GPU Availability
```python
# Cell 4: Verify CUDA GPU
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
```

### Step 7: Verify Datasets Exist
```python
# Cell 5: Verify M1 processed datasets
!ls -lh data/processed/ data/stub/
```

### Step 8: Run Unit Tests & Smoke Test
```python
# Cell 6: Run unit tests + fast smoke test on stub_50.jsonl
!python -m unittest tests/test_multitask.py -v
!python -m src.train.train_multitask --config configs/multitask.yaml --smoke-test --tiny-model
```

### Step 9: Run LID-Only Ablation ($\lambda_{\text{lid}}=1, \lambda_{\text{sent}}=0$)
```python
# Cell 7: Single-task LID-only control
!python -m src.train.train_multitask --config configs/multitask.yaml --mode lid_only
```

### Step 10: Run Sentiment-Only Ablation ($\lambda_{\text{lid}}=0, \lambda_{\text{sent}}=1$)
```python
# Cell 8: Single-task Sentiment-only control
!python -m src.train.train_multitask --config configs/multitask.yaml --mode sent_only
```

### Step 11–14: Run Joint Training & All 3 Weighting/Sampling Strategies
```python
# Cell 9A: Fixed Weighting (1.0, 1.0)
!python -m src.train.train_multitask --config configs/multitask.yaml --mode joint --weighting-strategy fixed --lambda-lid 1.0 --lambda-sent 1.0

# Cell 9B: Proportional Sampling
!python -m src.train.train_multitask --config configs/multitask.yaml --mode joint --weighting-strategy proportional --sampling-strategy proportional

# Cell 9C: Uncertainty Weighting
!python -m src.train.train_multitask --config configs/multitask.yaml --mode joint --weighting-strategy uncertainty --sampling-strategy proportional
```

### Step 15: Run Full Experiment Sweep (Generates All Plots & CSVs)
```python
# Cell 10: Run complete sweep (ablations + fixed + proportional + uncertainty)
# Generates:
#   outputs/multitask/weighting_search.csv
#   outputs/multitask/loss_curves.png
#   outputs/multitask/comparison_vs_separate.csv
#   checkpoints/multitask_best/
!python -m src.train.train_multitask --config configs/multitask.yaml --sweep
```

### Step 16–17: Run Inference & Export Standardized Predictions
```python
# Cell 11: Test single-sentence prediction & export all 4 JSONL files
!python -m src.inference.mt_predictor --checkpoint-dir checkpoints/multitask_best --text "Ana 3ayez coffee دلوقتي!" --export
!ls -lh predictions/mt_*.jsonl
```

### Step 18: Save & Download the Best Checkpoint (and Push to HF Hub `v1.0` Manually)
```python
# Cell 12: Copy artifacts & checkpoint to Google Drive
!cp -r checkpoints/multitask_best "/content/drive/MyDrive/El-Klam-3la-Eh/checkpoints/"
!cp -r outputs/multitask "/content/drive/MyDrive/El-Klam-3la-Eh/outputs/"
!cp predictions/mt_*.jsonl "/content/drive/MyDrive/El-Klam-3la-Eh/"
```

To push manually to **Hugging Face Hub (`v1.0`)** after training:
```python
# Cell 13 (Manual — only run when you are ready to upload)
from huggingface_hub import HfApi, login
login()  # Paste your HF write token interactively
api = HfApi()
repo_id = "<YOUR_HF_USERNAME>/el-klam-3la-eh-multitask"
api.create_repo(repo_id=repo_id, exist_ok=True)
api.upload_folder(
    folder_path="checkpoints/multitask_best",
    repo_id=repo_id,
    commit_message="Upload Model 3 Joint Multitask checkpoint v1.0",
)
api.create_tag(repo_id=repo_id, tag="v1.0", exist_ok=True)
```

---

## D. Exact Training & Inference Commands Reference

| Task | Exact Command |
|---|---|
| Smoke test (CPU/GPU) | `python -m src.train.train_multitask --config configs/multitask.yaml --smoke-test --tiny-model` |
| LID-only ablation | `python -m src.train.train_multitask --config configs/multitask.yaml --mode lid_only` |
| Sentiment-only ablation | `python -m src.train.train_multitask --config configs/multitask.yaml --mode sent_only` |
| Joint fixed weighting | `python -m src.train.train_multitask --config configs/multitask.yaml --mode joint --weighting-strategy fixed --lambda-lid 1.0 --lambda-sent 1.0` |
| Proportional sampling | `python -m src.train.train_multitask --config configs/multitask.yaml --mode joint --weighting-strategy proportional --sampling-strategy proportional` |
| Uncertainty weighting | `python -m src.train.train_multitask --config configs/multitask.yaml --mode joint --weighting-strategy uncertainty --sampling-strategy proportional` |
| Full experiment sweep | `python -m src.train.train_multitask --config configs/multitask.yaml --sweep` |
| Resume interrupted run | `python -m src.train.train_multitask --config configs/multitask.yaml --resume checkpoints/multitask_best/last_state.pt` |
| Export predictions | `python -m src.inference.mt_predictor --checkpoint-dir checkpoints/multitask_best --export` |
| Single-text inference | `python -m src.inference.mt_predictor --checkpoint-dir checkpoints/multitask_best --text "Ana 3ayez coffee"` |

---

## E. Expected Outputs

- **After `--sweep`:**
  - `outputs/multitask/weighting_search.csv`
  - `outputs/multitask/loss_curves.png`
  - `outputs/multitask/comparison_vs_separate.csv`
  - `checkpoints/multitask_best/multitask_model.pt`
  - `checkpoints/multitask_best/multitask_config.yaml`
  - `checkpoints/multitask_best/README.md` + tokenizer files
- **After `mt_predictor --export`:**
  - `predictions/mt_lid_val.jsonl`
  - `predictions/mt_lid_test.jsonl`
  - `predictions/mt_sent_val.jsonl`
  - `predictions/mt_sent_test.jsonl`

---

## F. Troubleshooting

- **CUDA Out-of-Memory (OOM):** Reduce `batch_size` to `8` and increase `gradient_accumulation_steps` to `4` (or pass `--batch-size 8`), or reduce `max_length` in `configs/multitask.yaml` from `128` to `96`.
- **Missing Datasets:** Ensure `data/processed/{lid,sent,both}_{train,val,test}.jsonl` exist. If `both_val.jsonl` is missing, the trainer logs a warning and falls back to `lid_val` + `sent_val` without fabricating joint metrics.
- **Missing Checkpoints:** Run training before `mt_predictor.py`, or pass `--checkpoint-dir` pointing to the saved directory.
- **Incorrect Label Mappings:** Canonical mappings are imported directly from `src/data/loaders.py` (`LID_IDS = {"AR": 0, "EN": 1, "OTHER_NE": 2}`, `SENTIMENT_IDS = {"Positive": 0, "Negative": 1, "Neutral": 2}`).
- **Tokenizer Mismatch:** `MultitaskPredictor` loads the tokenizer saved inside `checkpoints/multitask_best/` first, falling back to `xlm-roberta-base`.
- **Missing Dependencies:** Run `pip install -r requirements.txt`.
- **M5 Interface Incompatibility:** `MultitaskPredictor` inherits directly from `src/inference/base.py:BasePredictor` and returns `PredictionResult`.
- **Colab Session Interruption:** Resume from `checkpoints/multitask_best/last_state.pt` using `--resume`.

---

## G. Final Verification Checklist

- [x] `SharedEncoder`, `LIDHead`, `SentimentHead`, `MultitaskModel` implemented
- [x] `MultitaskRawDataset`, `MultitaskCollator`, `TaskAwareBatchSampler` implemented
- [x] `configs/multitask.yaml` created
- [x] `src/train/train_multitask.py` implemented (3 strategies + ablations + sweep + early stopping)
- [x] `src/inference/mt_predictor.py` implemented (`BasePredictor` contract + JSONL export)
- [x] `docs/multitask_design.md` and `MEMBER_4_HANDOVER.md` created
- [x] Unit & integration tests (`tests/test_multitask.py`) + CPU smoke test verified locally
- [ ] Full GPU training & `--sweep` on Google Colab (to be run by Member 4 on Colab GPU)
- [ ] Prediction export (`mt_{lid,sent}_{val,test}.jsonl`) after GPU training
- [ ] External Model 2 / M3 separate baseline metrics filled into `comparison_vs_separate.csv` once shared by team
- [ ] Manual Hugging Face Hub `v1.0` upload (optional, user-triggered)
