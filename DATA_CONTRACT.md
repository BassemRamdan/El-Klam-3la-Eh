# Data Contract (JSONL)

Each line is one UTF-8 JSON object. Raw source text is immutable; normalized text is stored separately.

## Required common fields

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Stable source/row identifier; annotation IDs use `annotation:<Sample_ID>`. |
| `text` | string | Original raw text. Never overwritten by normalization. |
| `normalized_text` | string | Output of `normalize_arabic`; raw/normalized ablation input. |
| `tokens` | array[string] | Ordered tokens aligned with token-level LID labels. |
| `lid_tags` | array[string] | One label per token: `AR`, `EN`, or `OTHER_NE`. |
| `task` | string | `lid`, `sent`, or `both`. |
| `source` | string | Original corpus or annotation workbook identifier. |

## Task-specific fields

- `sentiment`: `Positive`, `Negative`, or `Neutral`; present for sentiment and multitask rows.
- `label_quality`: `weak_automatic_lexicon_requires_manual_review` for the current automatically generated sentiment labels.
- `language_group`: `Mixed`, `Arabic Only`, `English Only`, or `Other` for LID corpus split diagnostics.
- `split` is represented by the file name and the companion split-ID CSV rather than changing the source row.

## Files

- `data/processed/lid_{train,val,test}.jsonl`
- `data/processed/lid_external_test.jsonl` (the supplied `MSA_TEST.txt` + `EGY_TEST.txt` benchmark sources)
- `data/processed/sent_{train,val,test}.jsonl`
- `data/processed/both_{train,val,test}.jsonl`
- `data/splits/lid_split_ids.csv`
- `data/splits/annotation_split_ids.csv`

## Label conventions

- LID is token-level: `AR=Arabic`, `EN=Latin-script English`, `OTHER_NE=numbers/punctuation/other non-English-script tokens`.
- Sentiment IDs in the loader: Positive=0, Negative=1, Neutral=2.
- LID IDs in the loader: AR=0, EN=1, OTHER_NE=2.
- `-100` is used as the padded/ignored LID target; `<PAD>` has ID 0 and `<UNK>` has ID 1 in vocabularies.

## Split and leakage policy

- Seed: 42.
- Main LID corpus: stratified 80/10/10 train/validation/test split by script-composition group.
- Supplied `MSA_TEST.txt` and `EGY_TEST.txt` remain untouched and are exported separately as `lid_external_test.jsonl`.
- Duplicate keys are computed from normalized text across source pools; external test rows take priority and are excluded from the main split pool.
- Sentiment annotation rows use a stratified 70/15/15 split. These labels are weak automatic labels and must not be represented as human gold annotations.
