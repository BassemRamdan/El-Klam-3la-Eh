# Dataset Decision & Provenance Audit

## Selected Corpora

| Dataset | Task(s) | Split Sizes (After Cleaning) | License & Provenance | Known Limitations |
|---|---|---|---|---|
| **ArE-CSTD** (`MSA_TRAIN.txt`, `MSA_TEST.txt`, `EGY_TEST.txt`) | Word-level LID (`AR`, `EN`, `OTHER_NE`) | Train `78,748` / Val `9,843` / Test `9,844` / External Test `19,980` | `SDAIANCAI/Ar-En-Code-Switching-Textual-Dataset` (**CC BY-NC-SA 4.0**) | GPT-4-generated synthetic CS text; Arabizi removed upstream; token tags derived via script/Franco regex rules. |
| **Egyptian Sentiment Dataset** (`ehab215/egyptian_sentiment_analysis_dataset`) | Downstream Sentiment (`Positive`, `Negative`, `Neutral`) | Train `4,655` / Val `582` / Test `582` (Total `5,820`) | Public Hugging Face dataset (`Positive`: 2,674, `Negative`: 2,271, `Neutral`: 875) | Mostly Egyptian Arabic script without English CS; complements the CS LID corpus cleanly for multitask training. |
| **Self-Annotated CS Benchmark** (`data/self_annotated/sample.jsonl`) | Joint LID + Sentiment (`task="both"`) | Total `254` (Train `177` / Val `38` / Test `39`) | 204 clean Egyptian tweets + 50 curated Arabic-English-Franco CS sentences | 204 tweet subset retains initial lexicon sentiment (`weak_lexicon_cleaned_needs_spot_check`); 46 corrupted `positivenegative` rows from the original workbook were removed and replaced with real CS/Franco examples. |
| **Egyptian Tweets Workbook** (`2.Egyptian Tweets.xlsx`) | Raw EDA & clean Arabic tweet source | `39,451` deduplicated rows (`46` artifact rows flagged) | Supplied workbook (`Year=2019`; redistribution license unspecified) | No gold sentiment column; contains `46` rows where digits were replaced with `positive`/`negative` placeholders and row 0 `'review'`. Excluded from git raw distribution and flagged by `has_corrupted_placeholder()`. |

## Notes on Official Spec Alignment

- **Why not LinCE MSA-EA?** LinCE's `lid_msaea` / `ner_msaea` subsets label MSA vs. Egyptian Arabic rather than Arabic vs. English. Using ArE-CSTD for Arabic-English LID + our curated Franco/CS self-annotated benchmark directly covers Arabic, English, and Franco.
- **Public Gold Sentiment Fix:** Adding `ehab215/egyptian_sentiment_analysis_dataset` resolves the absence of gold sentiment labels in the initial workbook and yields an `89.86%` accuracy (`0.8683` macro-F1) TF-IDF sanity baseline on `sent_test`.
