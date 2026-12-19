"""Subword tokenization, word_ids() label alignment, and Arabic vs. Franco splitting analysis."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.data.normalizer import is_franco_token, normalize_arabic


def load_hf_tokenizer(backbone: str = "xlm-roberta-base") -> PreTrainedTokenizerBase:
    """Load tokenizer from local HF cache if available, otherwise download."""
    try:
        return AutoTokenizer.from_pretrained(backbone, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(backbone)


def align_word_labels_to_subwords(
    word_ids: Sequence[Optional[int]],
    word_label_ids: Sequence[int],
    ignore_index: int = -100,
) -> List[int]:
    """Label only the first subword of each word; mask continuation subwords & specials with -100."""
    aligned: List[int] = []
    prev_word: Optional[int] = None
    for w_id in word_ids:
        if w_id is None:
            aligned.append(ignore_index)
        elif w_id != prev_word and w_id < len(word_label_ids):
            aligned.append(int(word_label_ids[w_id]))
        else:
            aligned.append(ignore_index)
        prev_word = w_id
    return aligned


def analyze_subword_splitting(
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[dict],
    max_records: int = 500,
) -> List[dict]:
    """Compare subwords-per-word and split fraction across Arabic script, Raw Franco, Norm Franco, and English."""
    buckets: Dict[str, List[int]] = {
        "Arabic Script": [],
        "Franco (Raw)": [],
        "Franco (Normalized)": [],
        "English": [],
    }
    for row in list(records)[:max_records]:
        for tok in row.get("tokens", []):
            if re.search(r"[\u0600-\u06FF]", tok):
                sub = tokenizer.tokenize(tok)
                buckets["Arabic Script"].append(max(1, len(sub)))
            elif is_franco_token(tok):
                sub_raw = tokenizer.tokenize(tok)
                sub_norm = tokenizer.tokenize(normalize_arabic(tok))
                buckets["Franco (Raw)"].append(max(1, len(sub_raw)))
                buckets["Franco (Normalized)"].append(max(1, len(sub_norm)))
            elif re.search(r"[A-Za-z]", tok):
                sub = tokenizer.tokenize(tok)
                buckets["English"].append(max(1, len(sub)))

    stats: List[dict] = []
    for cat, counts in buckets.items():
        if not counts:
            stats.append({"category": cat, "word_count": 0, "mean_subwords": 0.0, "split_fraction": 0.0})
            continue
        split_frac = sum(1 for c in counts if c > 1) / len(counts)
        stats.append({
            "category": cat,
            "word_count": len(counts),
            "mean_subwords": round(sum(counts) / len(counts), 3),
            "split_fraction": round(split_frac, 4),
        })
    return stats
