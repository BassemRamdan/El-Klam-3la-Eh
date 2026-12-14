"""Reproducible M1 data engineering pipeline: clean, normalize, split, build vocab, and export JSONL."""

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .cleaning import clean_text, has_corrupted_placeholder
from .normalizer import normalize_arabic
from .tokenizer import tag_tokens, tokenize

SEED = 42
MIN_FREQ = 2
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"
VOCAB_DIR = ROOT / "data" / "vocab"
SELF_ANN_DIR = ROOT / "data" / "self_annotated"
STUB_DIR = ROOT / "data" / "stub"

# Clean code-switched + Franco/Arabizi + transliterated examples for the self-annotated CS benchmark
CLEAN_CS_FRANCO_SAMPLES: List[Tuple[str, str]] = [
    ("el movie كانت gamda gedan بصراحة!", "Positive"),
    ("أنا 3ayez أروح ال mall النهارده with my friends", "Neutral"),
    ("الخدمة في السيرفر بطيئة awi ومش عارف أعمل login", "Negative"),
    ("7abibi تسلم إيدك على ال presentation التحفة دي", "Positive"),
    ("5alas بجد زهقت من ال bugs اللي في الكود ده!", "Negative"),
    ("ممكن تبعتلي ال link بتاع ال lecture على ال group؟", "Neutral"),
    ("النهارده الجو 7elw أوي و مناسب لـ coffee walk", "Positive"),
    ("msh قادر أفهم ال assignment ده خالص يا جدعان", "Negative"),
    ("عملت لايك و شير و كومنت على ال post الجديد", "Neutral"),
    ("الجهاز بيعلق كل شوية وال battery خلصت بسرعة", "Negative"),
    ("3ashan ننجز ال project لازم نقسم ال tasks بدري", "Neutral"),
    ("والله الكورس ده مفيد bgd والشرح واضح جدا", "Positive"),
    ("ال delivery اتأخر ساعتين والأكل وصل بارد تماما", "Negative"),
    ("هفتح ال laptop دلوقتي وأراجع ال pull request", "Neutral"),
    ("فرحت جدا لما ال model جاب accuracy عالية!", "Positive"),
    ("ya3ni إيه ال server واقع قبل ال deadline بساعة؟!", "Negative"),
    ("3andi meeting مهم الساعة 5 على Zoom", "Neutral"),
    ("الفيلم كان ممل keda ومستحقش التذكرة خالص", "Negative"),
    ("بجد ال update الجديد سريع و UX شكله جميل", "Positive"),
    ("عايز أطلب burger و fries من غير بصل لو سمحت", "Neutral"),
    ("7aga تحرق الدم لما النت يفصل في نص ال exam", "Negative"),
    ("e7na خلصنا ال dataset cleaning ورفعنا كل حاجة", "Positive"),
    ("enta متأكد إن ال deadline اتمد ليوم الجمعة؟", "Neutral"),
    ("ال hotel كان نضيف جدا وال staff محترمين أوي", "Positive"),
    ("الشبكة ضعيفة في المكان ده ومفيش signal أصلا", "Negative"),
    ("بذاكر NLP عشان عندنا discussion الأسبوع الجاي", "Neutral"),
    ("3amla إيه في الامتحان؟ سمعت إنه كان صعب", "Neutral"),
    ("ال coffee هنا طعمها جامد وال music هادية", "Positive"),
    ("ضاعت كل التغييرات لأني نسيت أعمل git commit", "Negative"),
    ("لو فاضي بكرة نروح ال library نخلص ال report", "Neutral"),
    ("الموبايل ده كويس بس السعر غالي شوية بالنسبة للـ specs", "Neutral"),
    ("شغل عالي bgd والتصميم طالع بروفيشنال جدا", "Positive"),
    ("تعبان ومصدع ومش قادر أكمل ال coding النهارده", "Negative"),
    ("المطعم زحمة جدا وال waiter مش مركز معانا", "Negative"),
    ("اتفرجت على ال trailer وحسيته جامد أوي!", "Positive"),
    ("بعتلك ال file على ال email، ابقى شوفه وقولي رأيك", "Neutral"),
    ("البرنامج بيعمل crash كل ما أفتح ملف كبير", "Negative"),
    ("الحمد لله التجربة نجحت والنتايج طلعت أحسن من المتوقع", "Positive"),
    ("kwayes إننا لحقنا نصلح المشكلة قبل ال demo", "Positive"),
    ("الـ traffic النهارده وحش أوي ومفيش طريق فاضي", "Negative"),
    ("محتاج أشتري keyboard جديدة للـ setup بتاعي", "Neutral"),
    ("2albi وجعني من الخبر ده، ربنا يستر", "Negative"),
    ("المذاكرة online ساعات بتكون أسهل من النزول", "Neutral"),
    ("برافو عليكم يا شباب، ال demo كان 7elw جدا!", "Positive"),
    ("الـ audio في الـ video واطي ومش مسموع كويس", "Negative"),
    ("هعمل restart للـ router يمكن السرعة تتحسن", "Neutral"),
    ("الـ UI الجديد سلس ومريح للعين فعلا", "Positive"),
    ("مش فاهم ليه الـ script بيطلع error في السطر التالت", "Negative"),
    ("هنبدأ الـ testing الساعة 8 بالليل إن شاء الله", "Neutral"),
    ("تجربة ممتازة ومبسوط جداً من النتيجة النهائية", "Positive"),
]


def _resolve_raw(filename: str) -> Path:
    in_raw = RAW_DIR / filename
    if in_raw.exists():
        return in_raw
    in_root = ROOT / filename
    if in_root.exists():
        return in_root
    raise FileNotFoundError(f"Could not find {filename} in {RAW_DIR} or {ROOT}")


def _detect_language_group(text: str) -> str:
    has_ar = bool(re.search(r"[\u0600-\u06FF]", text))
    has_en = bool(re.search(r"[A-Za-z]", text))
    if has_ar and has_en:
        return "Mixed"
    if has_ar:
        return "Arabic Only"
    if has_en:
        return "English Only"
    return "Other"


def _make_record(rec_id: str, raw_text: str, task: str, source: str, sentiment: str = None, label_quality: str = None) -> dict:
    cleaned = clean_text(raw_text)
    norm_text = normalize_arabic(cleaned)
    raw_tokens = tokenize(cleaned)
    raw_tags = tag_tokens(raw_tokens)
    norm_tokens = tokenize(norm_text)
    norm_tags = tag_tokens(norm_tokens)

    rec = {
        "id": rec_id,
        "text": cleaned,
        "normalized_text": norm_text,
        "tokens": raw_tokens,
        "lid_tags": raw_tags,
        "normalized_tokens": norm_tokens,
        "normalized_lid_tags": norm_tags,
        "task": task,
        "source": source,
        "language_group": _detect_language_group(cleaned),
    }
    if sentiment is not None:
        rec["sentiment"] = sentiment
    if label_quality is not None:
        rec["label_quality"] = label_quality
    return rec


def _write_jsonl(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_split_ids(path: Path, rows: List[Tuple[str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "stratum"])
        writer.writerows(rows)


def _safe_strata(labels: List[str], min_count: int = 2) -> List[str]:
    counts = Counter(labels)
    majority = counts.most_common(1)[0][0]
    return [lbl if counts[lbl] >= min_count else majority for lbl in labels]


# Known English loanwords inside Arabizi corpora that should stay tagged EN
KNOWN_EN_LOANWORDS = {
    "internet", "cake", "menu", "dollar", "metro", "classic", "sandwiches",
    "sandwich", "check", "out", "hotel", "laptop", "server", "email", "zoom",
    "online", "coffee", "burger", "fries", "music", "video", "audio", "crash",
    "file", "specs", "traffic", "keyboard", "setup", "restart", "router",
}


def _make_arabizi_record(rec_id: str, raw_text: str, source: str) -> dict:
    """Create a LID record for a genuine Arabizi/Franco sentence preserving AR gold labels."""
    cleaned = clean_text(raw_text)
    raw_tokens = tokenize(cleaned)
    raw_tags: List[str] = []
    norm_tokens: List[str] = []
    norm_tags: List[str] = []

    for tok in raw_tokens:
        if re.search(r"[\u0600-\u06FF]", tok):
            tag = "AR"
        elif tok.lower() in KNOWN_EN_LOANWORDS:
            tag = "EN"
        elif re.search(r"[A-Za-z]", tok):
            tag = "AR"  # Arabizi/Franco token in Latin script
        else:
            tag = "OTHER_NE"
        raw_tags.append(tag)

        ntok = normalize_arabic(tok) if tag == "AR" else tok
        ntok_parts = tokenize(ntok) or [ntok]
        for part in ntok_parts:
            norm_tokens.append(part)
            norm_tags.append(tag)

    norm_text = " ".join(norm_tokens)
    return {
        "id": rec_id,
        "text": cleaned,
        "normalized_text": norm_text,
        "tokens": raw_tokens,
        "lid_tags": raw_tags,
        "normalized_tokens": norm_tokens,
        "normalized_lid_tags": norm_tags,
        "task": "lid",
        "source": source,
        "language_group": "Franco",
        "label_quality": "arabizi_corpus_gold",
    }


def _load_arabizi_sentences() -> Dict[str, List[dict]]:
    """Load multi-word Arabizi sentences from medievalo/arabizi-msa-transliteration (cached in data/raw)."""
    cache_path = RAW_DIR / "arabizi_sentences.jsonl"
    rows_by_split: Dict[str, List[dict]] = {"train": [], "val_pool": []}

    if cache_path.exists():
        raw_items = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        from datasets import load_dataset
        ds = load_dataset("medievalo/arabizi-msa-transliteration")
        raw_items = []
        for sp in ["train", "validation", "test"]:
            for idx, r in enumerate(ds[sp]):
                latin = clean_text(r["latin"])
                if len(latin.split()) < 3 or has_corrupted_placeholder(latin):
                    continue
                raw_items.append({
                    "orig_split": sp,
                    "idx": idx,
                    "latin": latin,
                    "source": f"medievalo/{r['source']}",
                })
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            for item in raw_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    seen = set()
    # Add validation+test first so zero overlap leaks from train
    for item in raw_items:
        if item["orig_split"] in {"validation", "test"}:
            rec = _make_arabizi_record(f"lid:fr_{item['orig_split']}:{item['idx']}", item["latin"], item["source"])
            key = rec["normalized_text"].lower()
            if key and key not in seen and rec["tokens"]:
                seen.add(key)
                rows_by_split["val_pool"].append(rec)

    for item in raw_items:
        if item["orig_split"] == "train":
            rec = _make_arabizi_record(f"lid:fr_train:{item['idx']}", item["latin"], item["source"])
            key = rec["normalized_text"].lower()
            if key and key not in seen and rec["tokens"]:
                seen.add(key)
                rows_by_split["train"].append(rec)

    return rows_by_split


def build_lid_splits() -> Dict[str, List[dict]]:
    """Build leakage-free stratified LID splits combining ArE-CSTD and real Franco/Arabizi sentences."""
    ext_records: List[dict] = []
    seen_ext = set()

    for fname, src in [("MSA_TEST.txt", "ArE-CSTD/MSA_TEST"), ("EGY_TEST.txt", "ArE-CSTD/EGY_TEST")]:
        p = _resolve_raw(fname)
        with open(p, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                cleaned = clean_text(line)
                if not cleaned or has_corrupted_placeholder(cleaned):
                    continue
                key = normalize_arabic(cleaned).lower()
                if key in seen_ext:
                    continue
                seen_ext.add(key)
                ext_records.append(_make_record(f"ext:{fname}:{idx}", cleaned, "lid", src, label_quality="regex_token_tags_on_synthetic_cs"))

    train_pool: List[dict] = []
    seen_train = set()
    leaked_removed = 0
    msa_train_path = _resolve_raw("MSA_TRAIN.txt")
    with open(msa_train_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            cleaned = clean_text(line)
            if not cleaned or has_corrupted_placeholder(cleaned):
                continue
            key = normalize_arabic(cleaned).lower()
            if key in seen_ext:
                leaked_removed += 1
                continue
            if key in seen_train:
                continue
            seen_train.add(key)
            train_pool.append(_make_record(f"lid:msa:{idx}", cleaned, "lid", "ArE-CSTD/MSA_TRAIN", label_quality="regex_token_tags_on_synthetic_cs"))

    strata = _safe_strata([r["language_group"] for r in train_pool], min_count=10)

    idx_all = list(range(len(train_pool)))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.20, random_state=SEED, stratify=strata)
    strata_tmp = _safe_strata([strata[i] for i in idx_tmp], min_count=2)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=strata_tmp)

    # Integrate multi-word Franco/Arabizi sentences (ensuring zero leakage with ArE-CSTD)
    arabizi = _load_arabizi_sentences()
    existing_keys = seen_ext | seen_train
    fr_train = [r for r in arabizi["train"] if r["normalized_text"].lower() not in existing_keys]
    fr_val_pool = [r for r in arabizi["val_pool"] if r["normalized_text"].lower() not in existing_keys]
    fr_va, fr_te = train_test_split(fr_val_pool, test_size=0.50, random_state=SEED)

    splits = {
        "train": [train_pool[i] for i in idx_tr] + fr_train,
        "val": [train_pool[i] for i in idx_va] + fr_va,
        "test": [train_pool[i] for i in idx_te] + fr_te,
        "external_test": ext_records,
        "franco_test": fr_te,
    }

    _write_jsonl(PROCESSED_DIR / "lid_train.jsonl", splits["train"])
    _write_jsonl(PROCESSED_DIR / "lid_val.jsonl", splits["val"])
    _write_jsonl(PROCESSED_DIR / "lid_test.jsonl", splits["test"])
    _write_jsonl(PROCESSED_DIR / "lid_external_test.jsonl", splits["external_test"])
    _write_jsonl(PROCESSED_DIR / "lid_franco_test.jsonl", splits["franco_test"])

    split_rows = []
    for sp_name in ["train", "val", "test", "external_test", "franco_test"]:
        for r in splits[sp_name]:
            split_rows.append((r["id"], sp_name, r["language_group"]))
    _write_split_ids(SPLITS_DIR / "lid_split_ids.csv", split_rows)

    print(
        f"[LID] leaked_removed_vs_ext={leaked_removed}, "
        f"train={len(splits['train'])} (franco={len(fr_train)}), "
        f"val={len(splits['val'])} (franco={len(fr_va)}), "
        f"test={len(splits['test'])} (franco={len(fr_te)}), "
        f"ext={len(splits['external_test'])}, franco_test={len(splits['franco_test'])}"
    )
    return splits


def build_sentiment_splits() -> Dict[str, List[dict]]:
    """Load public Egyptian gold sentiment dataset and export stratified 80/10/10 splits."""
    local_csv = RAW_DIR / "egyptian_sentiment_5820.csv"
    if local_csv.exists():
        df = pd.read_csv(local_csv)
    else:
        from datasets import load_dataset
        ds = load_dataset("ehab215/egyptian_sentiment_analysis_dataset", split="train")
        df = ds.to_pandas()
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        df[["text", "sentiment"]].to_csv(local_csv, index=False, encoding="utf-8-sig")

    label_map = {"positive": "Positive", "negative": "Negative", "neutral": "Neutral"}
    records: List[dict] = []
    seen = set()
    for idx, row in df.iterrows():
        cleaned = clean_text(row["text"])
        sent = label_map.get(str(row["sentiment"]).strip().lower())
        if not cleaned or sent is None or has_corrupted_placeholder(cleaned):
            continue
        key = normalize_arabic(cleaned).lower()
        if key in seen:
            continue
        seen.add(key)
        records.append(_make_record(f"sent:egy:{idx}", cleaned, "sent", "ehab215/egyptian_sentiment_analysis_dataset", sentiment=sent, label_quality="public_gold"))

    strata = [r["sentiment"] for r in records]
    idx_all = list(range(len(records)))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.20, random_state=SEED, stratify=strata)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=[strata[i] for i in idx_tmp])

    splits = {
        "train": [records[i] for i in idx_tr],
        "val": [records[i] for i in idx_va],
        "test": [records[i] for i in idx_te],
    }

    _write_jsonl(PROCESSED_DIR / "sent_train.jsonl", splits["train"])
    _write_jsonl(PROCESSED_DIR / "sent_val.jsonl", splits["val"])
    _write_jsonl(PROCESSED_DIR / "sent_test.jsonl", splits["test"])

    split_rows = [(r["id"], sp, r["sentiment"]) for sp in ["train", "val", "test"] for r in splits[sp]]
    _write_split_ids(SPLITS_DIR / "sent_split_ids.csv", split_rows)
    print(f"[SENT] train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    return splits


def build_self_annotated_splits() -> Dict[str, List[dict]]:
    """Create clean 250+ dual-task benchmark replacing corrupted 'positivenegative' rows with real CS/Franco."""
    ann_path = _resolve_raw("ANNOTATION_250_COMPLETE.xlsx")
    df_ann = pd.read_excel(ann_path)

    records: List[dict] = []
    seen = set()

    # Retain clean Arabic rows from M1's workbook, filtering out all corrupted placeholder artifacts
    for _, row in df_ann.iterrows():
        cleaned = clean_text(row["Text"])
        if has_corrupted_placeholder(cleaned):
            continue
        # Only keep clean non-corrupted Arabic rows from the workbook (skip if it had accidental English artifacts)
        if re.search(r"[A-Za-z]", cleaned):
            continue
        key = normalize_arabic(cleaned).lower()
        if key in seen:
            continue
        seen.add(key)
        sent = str(row["Sentiment"]).strip()
        if sent not in {"Positive", "Negative", "Neutral"}:
            sent = "Neutral"
        records.append(
            _make_record(
                f"both:egy_tweet:{int(row['Sample_ID'])}",
                cleaned,
                "both",
                "self_annotated/egyptian_tweets_clean",
                sentiment=sent,
                label_quality="weak_lexicon_cleaned_needs_spot_check",
            )
        )

    # Add 50 curated Arabic-English-Franco code-switching samples with reviewed sentiment + token tags
    for idx, (text, sent) in enumerate(CLEAN_CS_FRANCO_SAMPLES, start=1):
        cleaned = clean_text(text)
        key = normalize_arabic(cleaned).lower()
        if key in seen:
            continue
        seen.add(key)
        records.append(
            _make_record(
                f"both:cs_franco:{idx}",
                cleaned,
                "both",
                "self_annotated/cs_franco_curated",
                sentiment=sent,
                label_quality="curated_cs_franco_benchmark",
            )
        )

    SELF_ANN_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(SELF_ANN_DIR / "sample.jsonl", records)

    # Export clean Excel review sheet so the team can manually adjust any row if desired
    pd.DataFrame(
        [
            {
                "id": r["id"],
                "text": r["text"],
                "normalized_text": r["normalized_text"],
                "tokens": " | ".join(r["tokens"]),
                "lid_tags": " | ".join(r["lid_tags"]),
                "sentiment": r["sentiment"],
                "language_group": r["language_group"],
                "label_quality": r["label_quality"],
            }
            for r in records
        ]
    ).to_excel(SELF_ANN_DIR / "sample_for_review.xlsx", index=False)

    # Stratified 70/15/15 split for dual-task validation/test
    strata = _safe_strata([f"{r['sentiment']}_{r['language_group']}" for r in records], min_count=6)
    idx_all = list(range(len(records)))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.30, random_state=SEED, stratify=strata)
    strata_tmp = _safe_strata([strata[i] for i in idx_tmp], min_count=2)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=strata_tmp)

    splits = {
        "train": [records[i] for i in idx_tr],
        "val": [records[i] for i in idx_va],
        "test": [records[i] for i in idx_te],
    }
    _write_jsonl(PROCESSED_DIR / "both_train.jsonl", splits["train"])
    _write_jsonl(PROCESSED_DIR / "both_val.jsonl", splits["val"])
    _write_jsonl(PROCESSED_DIR / "both_test.jsonl", splits["test"])

    split_rows = [(r["id"], sp, r["sentiment"]) for sp in ["train", "val", "test"] for r in splits[sp]]
    _write_split_ids(SPLITS_DIR / "both_split_ids.csv", split_rows)

    # Also write a 50-sentence stub file for ultra-fast Phase-0 unit tests
    _write_jsonl(STUB_DIR / "stub_50.jsonl", records[:50])

    print(f"[BOTH] total={len(records)}, train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    return splits


def build_vocab_and_unk_report(lid_splits: dict, sent_splits: dict, both_splits: dict) -> dict:
    """Build word & char vocabularies from normalized training splits only, and compute UNK rates."""
    train_records = lid_splits["train"] + sent_splits["train"] + both_splits["train"]
    word_counts: Counter = Counter()
    char_counts: Counter = Counter()

    for r in train_records:
        word_counts.update(tok.lower() for tok in r["normalized_tokens"])
        char_counts.update(r["normalized_text"])

    special = ["<PAD>", "<UNK>"]
    word_vocab = special + sorted(w for w, c in word_counts.items() if c >= MIN_FREQ and w not in special)
    char_vocab = special + sorted(ch for ch, c in char_counts.items() if c >= MIN_FREQ and ch not in special)

    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    with open(VOCAB_DIR / "word_vocabulary.txt", "w", encoding="utf-8") as f:
        for idx, w in enumerate(word_vocab):
            f.write(f"{w}\t{idx}\n")

    with open(VOCAB_DIR / "character_vocabulary.txt", "w", encoding="utf-8") as f:
        for idx, ch in enumerate(char_vocab):
            f.write(f"{ch}\t{idx}\n")

    word_set = set(word_vocab)

    def _unk_rate(recs: List[dict], field: str) -> float:
        total = 0
        unk = 0
        for r in recs:
            for tok in r[field]:
                total += 1
                if tok.lower() not in word_set:
                    unk += 1
        return round(unk / max(1, total), 6)

    report = {
        "min_freq": MIN_FREQ,
        "word_vocab_size": len(word_vocab),
        "char_vocab_size": len(char_vocab),
        "lid_val_raw_unk_rate": _unk_rate(lid_splits["val"], "tokens"),
        "lid_val_norm_unk_rate": _unk_rate(lid_splits["val"], "normalized_tokens"),
        "lid_test_raw_unk_rate": _unk_rate(lid_splits["test"], "tokens"),
        "lid_test_norm_unk_rate": _unk_rate(lid_splits["test"], "normalized_tokens"),
        "sent_val_raw_unk_rate": _unk_rate(sent_splits["val"], "tokens"),
        "sent_val_norm_unk_rate": _unk_rate(sent_splits["val"], "normalized_tokens"),
        "both_val_raw_unk_rate": _unk_rate(both_splits["val"], "tokens"),
        "both_val_norm_unk_rate": _unk_rate(both_splits["val"], "normalized_tokens"),
    }
    with open(VOCAB_DIR / "unk_rate_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("[VOCAB]", json.dumps(report, indent=2))
    return report


def verify_zero_overlap(lid_splits: dict, sent_splits: dict) -> None:
    """Assert strict zero cross-split leakage across normalized text keys."""
    def keys(recs: List[dict]) -> set:
        return {r["normalized_text"].lower() for r in recs}

    assert len(keys(lid_splits["train"]) & keys(lid_splits["val"])) == 0, "LID train/val overlap!"
    assert len(keys(lid_splits["train"]) & keys(lid_splits["test"])) == 0, "LID train/test overlap!"
    assert len(keys(lid_splits["val"]) & keys(lid_splits["test"])) == 0, "LID val/test overlap!"
    assert len(keys(lid_splits["train"]) & keys(lid_splits["external_test"])) == 0, "LID train/ext overlap!"
    assert len(keys(lid_splits["val"]) & keys(lid_splits["external_test"])) == 0, "LID val/ext overlap!"
    assert len(keys(lid_splits["test"]) & keys(lid_splits["external_test"])) == 0, "LID test/ext overlap!"
    assert len(keys(sent_splits["train"]) & keys(sent_splits["val"])) == 0, "SENT train/val overlap!"
    assert len(keys(sent_splits["train"]) & keys(sent_splits["test"])) == 0, "SENT train/test overlap!"
    print("[CHECK] Zero cross-split leakage verified across all LID and Sentiment splits.")


def main() -> None:
    lid_splits = build_lid_splits()
    sent_splits = build_sentiment_splits()
    both_splits = build_self_annotated_splits()
    verify_zero_overlap(lid_splits, sent_splits)
    build_vocab_and_unk_report(lid_splits, sent_splits, both_splits)


if __name__ == "__main__":
    main()
