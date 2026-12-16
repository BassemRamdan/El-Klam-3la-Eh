# Data Contract (JSONL)

Each line in `data/processed/*.jsonl` and `data/self_annotated/sample.jsonl` is one UTF-8 JSON object.
Raw text is never overwritten by normalization; both views are preserved for Member 5's ablations.

## Common Fields

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique stable row identifier (`lid:...`, `sent:...`, `both:...`). |
| `text` | string | Cleaned raw text (`<URL>` / `<USER>` masked, punctuation & emojis kept). |
| `normalized_text` | string | Output of `src.data.normalizer.normalize_arabic`. |
| `tokens` | list[str] | Word-level tokens extracted from `text`. |
| `lid_tags` | list[str] | Token-aligned LID tags: `AR`, `EN`, or `OTHER_NE`. |
| `normalized_tokens` | list[str] | Word-level tokens extracted from `normalized_text`. |
| `normalized_lid_tags` | list[str] | Token-aligned LID tags on `normalized_text`. |
| `task` | string | `lid`, `sent`, or `both`. |
| `source` | string | Upstream corpus identifier. |
| `language_group` | string | `Mixed`, `Arabic Only`, `English Only`, `Franco`, or `Other`. |

## Task-Specific Fields

- `sentiment`: `"Positive"`, `"Negative"`, or `"Neutral"` (present on `sent` and `both` rows).
- `dialect`: dialect tag (e.g., `msa`, `egypt`, `gulf`, `levant`, `magreb`) on `sent` and `both` rows for M5's by-dialect error analysis.
- `label_quality`: tracks provenance (`real_human_gold`, `real_human_conversational_cs`, `real_arabizi_corpus`, `curated_cs_franco_benchmark`, `weak_lexicon_cleaned_needs_spot_check`).

## Label & Index Conventions

- **LID IDs:** `AR = 0`, `EN = 1`, `OTHER_NE = 2` (padding / non-LID ignore index = `-100`).
- **Sentiment IDs:** `Positive = 0`, `Negative = 1`, `Neutral = 2` (non-sentiment ignore index = `-100`).
- **Vocabularies (`data/vocab/`):** `<PAD> = 0`, `<UNK> = 1`, built from normalized training splits (`min_freq = 2`, `25,953` words / `549` chars).

## Files Produced for M2–M5

- **LID:** `data/processed/lid_{train,val,test}.jsonl` (`18,353` / `1,754` / `1,756`) + `data/processed/lid_franco_test.jsonl` (`511`)
- **Sentiment:** `data/processed/sent_{train,val,test}.jsonl` (`11,229` / `1,248` / `2,994`)
- **Dual-Task (Self-Annotated):** `data/processed/both_{train,val,test}.jsonl` (`177` / `38` / `39`) + `data/self_annotated/sample.jsonl` (`254`)
- **Phase-0 Fast Stub:** `data/stub/stub_50.jsonl`
- **Split IDs:** `data/splits/{lid,sent,both}_split_ids.csv`

## Split & Zero-Leakage Policy

- Fixed random seed `42`.
- All duplicates are resolved on normalized lowercased text before splitting.
- Zero overlap across all train/val/test splits is verified automatically in `tests/test_pipeline_integrity.py`.
