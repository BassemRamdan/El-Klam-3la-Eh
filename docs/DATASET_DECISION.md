# Dataset Decision & Provenance Audit (100% Real Human Corpora)

All GPT-generated and synthetic text sources (`ArE-CSTD`, `msa_synthetic`, and synthetic sentiment templates) were **removed** so models train and evaluate strictly on authentic human language.

## Selected Real Corpora

| Dataset | Task(s) | Split Sizes (After Cleaning) | Provenance & Role | Known Limitations |
|---|---|---|---|---|
| **Spoken AR–EN CS + Real Arabizi** (`MagedSaeed/arabic-english-code-switching-text` + non-synthetic `rabeeeehh`/`akhanafer`/`darija` Arabizi) | Word-level LID (`AR`, `EN`, `OTHER_NE`) | Train `18,353` (`9,952` CS + `8,401` Franco) / Val `1,754` / Test `1,756` / Franco Test `511` | Real transcribed spoken AR–EN conversations + real social-media Arabizi + `arbml/Arabizi_Transliteration` (`9,568` lexicon entries) | Spoken CS includes natural dialectal variations and OOV English terms (`27.4%` raw UNK, `12.2%` normalized UNK); Arabizi tokens require morphology/context rather than Unicode script cues. |
| **ArSarcasm-v2** (`arbml/ArSarcasm_v2`) | Downstream Sentiment (`Positive`, `Negative`, `Neutral`) + Dialect | Train `11,229` / Val `1,248` / Test `2,994` (Total `15,471`) | Peer-reviewed Arabic tweet benchmark (WANLP 2021) with gold sentiment + dialect (`msa`, `egypt`, `gulf`, `levant`, `magreb`) | Real-world noisy tweets with sarcasm and class imbalance (`NEU`/`NEG` > `POS`), giving a realistic TF-IDF sanity baseline (`62.09%` acc / `0.5351` macro-F1). |
| **Self-Annotated CS Benchmark** (`data/self_annotated/sample.jsonl`) | Joint LID + Sentiment (`task="both"`) | Total `254` (Train `177` / Val `38` / Test `39`) | 204 clean 2019 Egyptian tweets + 50 curated Arabic-English-Franco CS sentences | 204 tweet subset retains initial lexicon sentiment (`weak_lexicon_cleaned_needs_spot_check`); 46 corrupted `positivenegative` rows from the original workbook were removed and replaced with real CS/Franco examples. |

## Notes on Official Spec Alignment

- **Why not LinCE MSA-EA?** LinCE's `lid_msaea` / `ner_msaea` subsets distinguish MSA vs. Egyptian Arabic without English. Combining real spoken AR–EN CS with real Arabizi gives genuine Arabic, English, and Franco coverage.
- **By-Dialect & By-Script Analysis:** `sent_*.jsonl` carries gold `dialect` tags (`msa`, `egypt`, `gulf`, `levant`, `magreb`) and `lid_franco_test.jsonl` isolates Franco sentences, directly enabling M5's required error analysis by script and by dialect.
