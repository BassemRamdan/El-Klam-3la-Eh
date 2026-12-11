# Member 1 Completion Status

## Implemented and verified in this package

- Existing source files preserved; SHA-256 comparison confirmed the original datasets, cleaned/normalized CSVs, and annotation workbooks were not modified.
- Expanded Arabic/Franco/Arabizi and selected Arabic-script English normalization.
- JSONL contract and task-specific LID, sentiment, and multitask outputs.
- Main LID corpus split stratified 80/10/10 with seed 42; provided MSA_TEST and EGY_TEST exported separately as external test.
- Duplicate overlap checks across main train/validation/test and external test: zero overlap.
- Training-only word/character vocabularies and validation/test UNK-rate report.
- Padded task-aware DataLoaders with LID/sentiment masks and raw/normalized view option.
- EDA charts and JSON statistics for label/script balance, sequence length, and switch points.
- 37 normalizer tests plus 5 DataLoader tests; all 42 pass.
- Sentiment sanity classifier compared with majority baseline.
- README, requirements, .gitignore, data contract, dataset decision, annotation guidance, and notebooks.

## Items that cannot honestly be marked fully complete without changing the user's data or obtaining external confirmation

1. **Public sentiment dataset:** none is present in the uploaded archive. The current 250-row sentiment data remains the same existing Egyptian Tweets sample, with lexicon-generated weak labels. A public gold sentiment corpus cannot be claimed without adding a new source, which the user explicitly prohibited.
2. **Manual annotation:** the current labels are automatic weak labels. A human reviewer must verify sentiment and LID labels before they can be called gold annotations. This package labels them explicitly as weak and supplies review guidance.
3. **Egyptian Tweets license:** the workbook itself does not provide a verifiable redistribution license or complete provenance. Do not upload raw tweets/workbook to a public repository until its original source/license is confirmed.
4. **LinCE:** no LinCE files are present in the uploaded archive. The existing MSA/Egyptian-Arabic data must not be described as LinCE.
5. **Hugging Face Hub v1.0:** the package is prepared locally, but publishing requires the user's account, repository choice, and explicit authentication. No remote upload was performed.

These are provenance, human-review, or account-authorized actions—not missing Python code. They are intentionally disclosed rather than falsely marked done.
