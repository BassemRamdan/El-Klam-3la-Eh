# Annotation Guidelines (Option 1 — Code-Switching LID & Sentiment)

## 1. Word-Level Language Identification (`lid_tags`)

Assign exactly one tag per token:
- **`AR`**:
  - Arabic-script words (both MSA and Egyptian dialect, e.g., `كانت`, `عشان`, `مبسوط`).
  - Franco / Arabizi tokens (e.g., `3ayez`, `7aga`, `5alas`, `gamda`, `gedan`, `msh`).
- **`EN`**:
  - English words in Latin script (e.g., `movie`, `server`, `deadline`, `zoom`).
  - Transliterated English words written in Arabic letters once normalized (e.g., `موفي → movie`, `كومنت → comment`, `لايك → like`) are tracked during normalization analysis.
- **`OTHER_NE`**:
  - Punctuation (`!`, `؟`, `.`, `,`), emojis (`😍`), standalone numbers (`2026`, `5`), masked placeholders (`<URL>`, `<USER>`), and named entities.

## 2. Tokenization Rules

- Keep `<URL>`, `<USER>`, and Franco alphanumeric tokens (`3ayez`, `7aga`) intact as single tokens.
- Separate punctuation from attached words (e.g., `(3ayez!)` → `(`, `3ayez`, `!`, `)`).
- Never strip negation words (`مش`, `لا`, `ما`, `لم`) or sentiment-bearing punctuation/emojis.

## 3. Sentence-Level Sentiment (`sentiment`)

- **`Positive`**: Clear satisfaction, praise, excitement, or positive opinion.
- **`Negative`**: Clear dissatisfaction, frustration, complaint, sadness, or anger.
- **`Neutral`**: Factual statements, questions, plans, or mixed/ambiguous sentiment without clear polarity.

## 4. Spot-Check Review Workflow

Review `data/self_annotated/sample_for_review.xlsx` (especially rows tagged `weak_lexicon_cleaned_needs_spot_check`) by reading the full sentence before confirming or updating `sentiment` and `lid_tags`.
