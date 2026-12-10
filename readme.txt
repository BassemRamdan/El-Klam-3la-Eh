# Member 1 – Data Engineering & Preprocessing
## Completed Tasks Report
**Project:** Cross-Lingual Code-Switching Analyzer  
**Track:** Option 1 – Arabic-English Code-Switching

### 1. Dataset Collection

Collected the datasets required to start the data preparation process:

- `MSA_TRAIN.txt`
- `MSA_TEST.txt`
- `EGY_TEST.txt`
- `2.Egyptian Tweets.xlsx`

The datasets provide Arabic text from different sources and domains, including MSA and Egyptian Arabic tweets.

### 2. Data Cleaning and Deduplication

Implemented `cleaning.py` using Python and Pandas to:

- Remove empty records.
- Clean unnecessary whitespace.
- Standardize spacing.
- Remove duplicate text samples.
- Prepare clean CSV files for the next processing stages.

**Results:**

| Dataset | Before Cleaning | After Cleaning |
|---|---:|---:|
| MSA | 100,000 | 99,905 |
| Egyptian Tweets | 40,001 | 39,451 |

Generated files:
- `MSA_CLEANED.csv`
- `EGYPTIAN_CLEANED.csv`

### 3. Arabic Text Normalization

Implemented `normalizer.py` to perform basic Arabic normalization, including:

- Removing Arabic diacritics.
- Removing Tatweel (ـ).
- Unifying Alef variations (أ، إ، آ) into ا.
- Unifying Alef Maqsura (ى) into ي.
- Removing unnecessary repeated whitespace.

The normalization process preserves English text and does not remove punctuation or negation.

Applied normalization using `apply_normalization.py`.

Generated files:
- `MSA_NORMALIZED.csv`
- `EGYPTIAN_NORMALIZED.csv`

Both raw and normalized text are retained.

### 4. Exploratory Data Analysis (EDA)

Implemented `eda.py` to analyze the datasets and understand their characteristics.

**MSA Dataset:**
- Total samples: 99,905
- Average words per sample: 9.45
- Average characters per sample: 53.28
- Shortest sample: 1 word
- Longest sample: 35 words

**Egyptian Tweets Dataset:**
- Total samples: 39,451
- Average words per sample: 10.05
- Average characters per sample: 48.35
- Shortest sample: 1 word
- Longest sample: 40 words

Also performed basic language distribution analysis using Arabic and English character patterns.

Generated visualizations:
- `sample_length_distribution.png`
- `MSA_language_distribution.png`
- `Egyptian_Tweets_language_distribution.png`

### 5. Annotation Preparation

Prepared a sample of 250 Egyptian tweets for annotation.

The sample contains:
- 204 Arabic Only samples.
- 46 Mixed samples.

Created annotation guidelines and prepared the annotation spreadsheet with the following fields:

- `Sample_ID`
- `Text`
- `Normalized_Text`
- `Sentiment`
- `Tokens`
- `LID_Tags`

Implemented token extraction and preliminary language identification:

- `AR`: Arabic tokens.
- `EN`: English tokens.
- `OTHER_NE`: Numbers and punctuation.

Also generated preliminary sentiment labels using a simple lexicon-based approach.

**Important:** The sentiment labels are preliminary automatic annotations and require manual review before being treated as ground truth.

Generated files:
- `ANNOTATION_GUIDELINES.md`
- `ANNOTATION_250.xlsx`
- `ANNOTATION_250_AUTO.xlsx`
- `ANNOTATION_250_COMPLETE.xlsx`

### 6. Vocabulary Construction

Implemented `build_vocabulary.py` to build word-level and character-level vocabularies from the training split.

Configuration:
- Minimum frequency: 2.
- Special tokens: `<PAD>` and `<UNK>`.
- Word-level vocabulary.
- Character-level vocabulary.

**Results:**

| Vocabulary | Size |
|---|---:|
| Word Vocabulary | 10,129 |
| Character Vocabulary | 218 |

Generated files:
- `word_vocabulary.txt`
- `character_vocabulary.txt`

### 7. Initial Dataset Splitting

Implemented `split_dataset.py` using Scikit-learn's `train_test_split`.

Configuration:
- Validation size: 10%.
- Random state: 42.
- Duplicate removal before splitting.

**Results:**

| Split | Samples |
|---|---:|
| Training | 89,934 |
| Validation | 9,993 |
| Total | 99,927 |

Verified:
- No duplicate samples within the training split.
- No duplicate samples within the validation split.
- No overlap between training and validation.

The existing test files were preserved:
- `MSA_TEST.txt`
- `EGY_TEST.txt`

### 8. Initial DataLoaders Implementation

Implemented a preliminary dataset and DataLoader setup using the annotated 250-sample dataset.

The implementation supports:
- Word-level representation.
- Character-level representation.
- LID labels.
- Sentiment labels.
- Preliminary multitask data handling.

**Results:**

| Component | Result |
|---|---:|
| Training samples | 200 |
| Validation samples | 50 |
| Training batches | 13 |
| Validation batches | 4 |

This is an initial implementation and still requires completion of the final task-masked loader interface and batch padding.

---

## Summary of Completed Work

The following main components have been implemented:

1. Dataset collection.
2. Data cleaning and duplicate removal.
3. Basic Arabic normalization.
4. Raw and normalized text generation.
5. Exploratory Data Analysis and visualizations.
6. Annotation guidelines and a 250-sample annotation set.
7. Preliminary tokenization and language identification.
8. Preliminary sentiment annotation.
9. Word and character vocabulary construction.
10. Initial train/validation splitting.
11. Preliminary DataLoaders implementation.

**Conclusion**

Member 1 has completed the initial data collection, cleaning, basic normalization, exploratory analysis, annotation preparation, vocabulary construction, and preliminary data preparation pipeline.

The generated datasets and files provide a foundation for the remaining normalization, final data contract, stratified splitting, and production-ready DataLoaders stages.