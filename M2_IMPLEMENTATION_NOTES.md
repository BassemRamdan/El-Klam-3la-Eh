# Member 2 implementation status

Implemented against the supplied `M2_Scratch_Transformer_Handoff` PDF and existing M1 interfaces.

## Added
- Eight scratch Transformer modules: embeddings, attention, multi-head attention, FFN, encoder, decoder, masks, and token tagger.
- Encoder-only three-class token LID model; decoder is implemented and unit-tested as required.
- ScratchPredictor implementing the shared `BasePredictor` contract.
- Training loop with AdamW, linear warm-up/decay, gradient clipping, validation macro token-F1, early stopping, checkpointing, CSV logs, and loss plot.
- Prediction export for validation, test, external test, and Franco-containing `both_test` split.
- 32-example actual stub overfit script and a small configurable hyperparameter sweep script.
- Architecture documentation and automated component / forbidden-module tests.

## Verification performed here
- `python -m pytest -q`: **60 passed**.
- `python -m compileall -q src tests`: passed.
- A tiny 16-train / 16-validation one-epoch smoke training run completed and the predictor loaded its checkpoint successfully. That temporary smoke checkpoint and its metrics were deliberately removed; they are not presented as a real model result.

## Important remaining execution steps
The full 78,748-row training job, full stub memorization run, multi-configuration sweep, and prediction exports must be run in the team's intended GPU/Colab environment. No full-dataset F1 score or trained checkpoint is claimed in this archive. Run:

```bash
python -m src.train.overfit_stub
python -m src.train.train_scratch
python -m src.train.hp_search_scratch --epochs 4
python -m src.train.export_scratch_predictions
```

For normalization ablation, train with default `--text-view normalized`, then repeat with `--text-view raw`. The optional `extra_token_features` hook accepts `[B,T,d_model]` features; the current M1 loader's character tensor is sentence-level `[B,C]`, so a token-aligned character encoder is not falsely claimed as complete.
