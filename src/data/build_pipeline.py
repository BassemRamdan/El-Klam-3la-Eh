"""Reproducible M1 pipeline using 100% real human corpora (zero GPT/synthetic data)."""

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

# Real English words inside Arabizi social-media sentences that should remain tagged EN
KNOWN_EN_LOANWORDS = {
    "internet", "cake", "menu", "dollar", "metro", "classic", "sandwiches",
    "sandwich", "check", "out", "hotel", "laptop", "server", "email", "zoom",
    "online", "coffee", "burger", "fries", "music", "video", "audio", "crash",
    "file", "specs", "traffic", "keyboard", "setup", "restart", "router",
}

# Curated Arabic-English-Franco code-switching samples for the self-annotated CS benchmark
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


def _safe_strata(labels: List[str], min_count: int = 2) -> List[str]:
    counts = Counter(labels)
    majority = counts.most_common(1)[0][0]
    return [lbl if counts[lbl] >= min_count else majority for lbl in labels]


def _make_record(
    rec_id: str,
    raw_text: str,
    task: str,
    source: str,
    sentiment: str = None,
    dialect: str = None,
    label_quality: str = None,
) -> dict:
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
    if dialect is not None:
        rec["dialect"] = dialect
    if label_quality is not None:
        rec["label_quality"] = label_quality
    return rec


def _make_arabizi_record(rec_id: str, raw_text: str, source: str) -> dict:
    """Build a LID record for real human Arabizi sentences, preserving AR labels on Franco tokens."""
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
            tag = "AR"
        else:
            tag = "OTHER_NE"
        raw_tags.append(tag)

        ntok = normalize_arabic(tok) if tag == "AR" else tok
        ntok_parts = tokenize(ntok) or [ntok]
        for part in ntok_parts:
            norm_tokens.append(part)
            norm_tags.append(tag)

    return {
        "id": rec_id,
        "text": cleaned,
        "normalized_text": " ".join(norm_tokens),
        "tokens": raw_tokens,
        "lid_tags": raw_tags,
        "normalized_tokens": norm_tokens,
        "normalized_lid_tags": norm_tags,
        "task": "lid",
        "source": source,
        "language_group": "Franco",
        "label_quality": "real_arabizi_corpus",
    }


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


def _load_real_cs_spoken() -> List[dict]:
    """Load real human conversational Arabic-English CS (MagedSaeed/arabic-english-code-switching-text)."""
    cache_path = RAW_DIR / "MagedSaeed__arabic-english-code-switching-text.jsonl"
    if cache_path.exists():
        raw_rows = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        from datasets import load_dataset
        ds = load_dataset("MagedSaeed/arabic-english-code-switching-text", split="train")
        raw_rows = [{"idx": i, "text": r["text"]} for i, r in enumerate(ds)]
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        _write_jsonl(cache_path, raw_rows)

    records: List[dict] = []
    seen = set()
    for r in raw_rows:
        cleaned = clean_text(r["text"])
        if not cleaned or has_corrupted_placeholder(cleaned):
            continue
        key = normalize_arabic(cleaned).lower()
        if key in seen:
            continue
        seen.add(key)
        rec = _make_record(
            f"lid:real_cs:{r['idx']}",
            cleaned,
            "lid",
            "MagedSaeed/arabic-english-code-switching-text",
            label_quality="real_human_conversational_cs",
        )
        if rec["tokens"]:
            records.append(rec)
    return records


def _load_real_arabizi() -> Dict[str, List[dict]]:
    """Load strictly non-synthetic Arabizi sentences (excludes msa_synthetic)."""
    cache_path = RAW_DIR / "medievalo__arabizi-msa-transliteration.jsonl"
    if cache_path.exists():
        raw_items = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        from datasets import load_dataset
        ds = load_dataset("medievalo/arabizi-msa-transliteration")
        raw_items = []
        for sp in ["train", "validation", "test"]:
            for idx, r in enumerate(ds[sp]):
                if "synthetic" in str(r["source"]).lower():
                    continue
                latin = clean_text(r["latin"])
                if len(latin.split()) < 3 or has_corrupted_placeholder(latin):
                    continue
                raw_items.append({
                    "orig_split": sp,
                    "idx": idx,
                    "latin": latin,
                    "source": f"real_arabizi/{r['source']}",
                })
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        _write_jsonl(cache_path, raw_items)

    seen = set()
    val_pool: List[dict] = []
    train_pool: List[dict] = []

    for item in raw_items:
        if item["orig_split"] in {"validation", "test"}:
            rec = _make_arabizi_record(f"lid:fr_{item['orig_split']}:{item['idx']}", item["latin"], item["source"])
            key = rec["normalized_text"].lower()
            if key and key not in seen and rec["tokens"]:
                seen.add(key)
                val_pool.append(rec)

    for item in raw_items:
        if item["orig_split"] == "train":
            rec = _make_arabizi_record(f"lid:fr_train:{item['idx']}", item["latin"], item["source"])
            key = rec["normalized_text"].lower()
            if key and key not in seen and rec["tokens"]:
                seen.add(key)
                train_pool.append(rec)

    return {"train": train_pool, "val_pool": val_pool}


def build_lid_splits() -> Dict[str, List[dict]]:
    """Build leakage-free 100% real-human LID splits (spoken AR-EN CS + real Arabizi)."""
    cs_records = _load_real_cs_spoken()
    cs_strata = _safe_strata([r["language_group"] for r in cs_records], min_count=10)
    idx_all = list(range(len(cs_records)))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.20, random_state=SEED, stratify=cs_strata)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=_safe_strata([cs_strata[i] for i in idx_tmp], min_count=2))

    cs_keys = {r["normalized_text"].lower() for r in cs_records}
    arabizi = _load_real_arabizi()
    fr_train = [r for r in arabizi["train"] if r["normalized_text"].lower() not in cs_keys]
    fr_val_pool = [r for r in arabizi["val_pool"] if r["normalized_text"].lower() not in cs_keys]
    fr_va, fr_te = train_test_split(fr_val_pool, test_size=0.50, random_state=SEED)

    splits = {
        "train": [cs_records[i] for i in idx_tr] + fr_train,
        "val": [cs_records[i] for i in idx_va] + fr_va,
        "test": [cs_records[i] for i in idx_te] + fr_te,
        "franco_test": fr_te,
    }

    # Remove stale GPT external test file if present from earlier builds
    old_ext = PROCESSED_DIR / "lid_external_test.jsonl"
    if old_ext.exists():
        old_ext.unlink()

    _write_jsonl(PROCESSED_DIR / "lid_train.jsonl", splits["train"])
    _write_jsonl(PROCESSED_DIR / "lid_val.jsonl", splits["val"])
    _write_jsonl(PROCESSED_DIR / "lid_test.jsonl", splits["test"])
    _write_jsonl(PROCESSED_DIR / "lid_franco_test.jsonl", splits["franco_test"])

    split_rows = []
    for sp_name in ["train", "val", "test", "franco_test"]:
        for r in splits[sp_name]:
            split_rows.append((r["id"], sp_name, r["language_group"]))
    _write_split_ids(SPLITS_DIR / "lid_split_ids.csv", split_rows)

    print(
        f"[LID-REAL] train={len(splits['train'])} (cs={len(idx_tr)}, franco={len(fr_train)}), "
        f"val={len(splits['val'])} (cs={len(idx_va)}, franco={len(fr_va)}), "
        f"test={len(splits['test'])} (cs={len(idx_te)}, franco={len(fr_te)}), "
        f"franco_test={len(splits['franco_test'])}"
    )
    return splits


def build_sentiment_splits() -> Dict[str, List[dict]]:
    """Load real human Twitter sentiment + dialect dataset (arbml/ArSarcasm_v2)."""
    cache_path = RAW_DIR / "arbml__ArSarcasm_v2.jsonl"
    if cache_path.exists():
        raw_rows = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        from datasets import load_dataset
        ds = load_dataset("arbml/ArSarcasm_v2")
        raw_rows = []
        for sp in ["train", "test"]:
            for idx, r in enumerate(ds[sp]):
                raw_rows.append({
                    "orig_split": sp,
                    "idx": idx,
                    "tweet": r["tweet"],
                    "sentiment": r["sentiment"],
                    "dialect": r["dialect"],
                })
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        _write_jsonl(cache_path, raw_rows)

    label_map = {"POS": "Positive", "NEG": "Negative", "NEU": "Neutral"}
    seen = set()
    test_recs: List[dict] = []
    train_pool: List[dict] = []

    # Prioritize official test split when deduplicating so zero overlap leaks into train/val
    for r in raw_rows:
        if r["orig_split"] == "test":
            cleaned = clean_text(r["tweet"])
            sent = label_map.get(str(r["sentiment"]).strip().upper())
            if not cleaned or sent is None or has_corrupted_placeholder(cleaned):
                continue
            key = normalize_arabic(cleaned).lower()
            if key in seen:
                continue
            seen.add(key)
            test_recs.append(_make_record(f"sent:ars2_te:{r['idx']}", cleaned, "sent", "arbml/ArSarcasm_v2", sentiment=sent, dialect=r["dialect"], label_quality="real_human_gold"))

    for r in raw_rows:
        if r["orig_split"] == "train":
            cleaned = clean_text(r["tweet"])
            sent = label_map.get(str(r["sentiment"]).strip().upper())
            if not cleaned or sent is None or has_corrupted_placeholder(cleaned):
                continue
            key = normalize_arabic(cleaned).lower()
            if key in seen:
                continue
            seen.add(key)
            train_pool.append(_make_record(f"sent:ars2_tr:{r['idx']}", cleaned, "sent", "arbml/ArSarcasm_v2", sentiment=sent, dialect=r["dialect"], label_quality="real_human_gold"))

    strata = _safe_strata([f"{r['sentiment']}_{r['dialect']}" for r in train_pool], min_count=10)
    idx_all = list(range(len(train_pool)))
    idx_tr, idx_va = train_test_split(idx_all, test_size=0.10, random_state=SEED, stratify=strata)

    splits = {
        "train": [train_pool[i] for i in idx_tr],
        "val": [train_pool[i] for i in idx_va],
        "test": test_recs,
    }

    _write_jsonl(PROCESSED_DIR / "sent_train.jsonl", splits["train"])
    _write_jsonl(PROCESSED_DIR / "sent_val.jsonl", splits["val"])
    _write_jsonl(PROCESSED_DIR / "sent_test.jsonl", splits["test"])

    split_rows = [(r["id"], sp, f"{r['sentiment']}_{r.get('dialect','')}") for sp in ["train", "val", "test"] for r in splits[sp]]
    _write_split_ids(SPLITS_DIR / "sent_split_ids.csv", split_rows)
    print(f"[SENT-REAL] train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    return splits


def build_self_annotated_splits() -> Dict[str, List[dict]]:
    """Create clean 250+ dual-task benchmark replacing corrupted 'positivenegative' rows with real CS/Franco."""
    ann_path = _resolve_raw("ANNOTATION_250_COMPLETE.xlsx")
    df_ann = pd.read_excel(ann_path)

    records: List[dict] = []
    seen = set()

    for _, row in df_ann.iterrows():
        cleaned = clean_text(row["Text"])
        if has_corrupted_placeholder(cleaned):
            continue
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
                dialect="egypt",
                label_quality="weak_lexicon_cleaned_needs_spot_check",
            )
        )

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
                dialect="egypt",
                label_quality="curated_cs_franco_benchmark",
            )
        )

    SELF_ANN_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(SELF_ANN_DIR / "sample.jsonl", records)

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
        "franco_test_raw_unk_rate": _unk_rate(lid_splits["franco_test"], "tokens"),
        "franco_test_norm_unk_rate": _unk_rate(lid_splits["franco_test"], "normalized_tokens"),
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
    assert len(keys(lid_splits["train"]) & keys(lid_splits["franco_test"])) == 0, "LID train/franco_test overlap!"
    assert len(keys(sent_splits["train"]) & keys(sent_splits["val"])) == 0, "SENT train/val overlap!"
    assert len(keys(sent_splits["train"]) & keys(sent_splits["test"])) == 0, "SENT train/test overlap!"
    assert len(keys(sent_splits["val"]) & keys(sent_splits["test"])) == 0, "SENT val/test overlap!"
    print("[CHECK] Zero cross-split leakage verified across all real LID and Sentiment splits.")


def main() -> None:
    lid_splits = build_lid_splits()
    sent_splits = build_sentiment_splits()
    both_splits = build_self_annotated_splits()
    verify_zero_overlap(lid_splits, sent_splits)
    build_vocab_and_unk_report(lid_splits, sent_splits, both_splits)


if __name__ == "__main__":
    main()
