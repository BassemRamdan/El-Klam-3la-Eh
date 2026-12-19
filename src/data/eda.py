"""Exploratory Data Analysis, switch-point metrics, and sanity baseline benchmarks."""

import json
from collections import Counter
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .loaders import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs" / "eda"


def _count_switches(tags: List[str]) -> int:
    lang_tags = [t for t in tags if t in {"AR", "EN"}]
    return sum(1 for a, b in zip(lang_tags, lang_tags[1:]) if a != b)


def summarize_corpus(records: List[dict]) -> dict:
    lengths = [len(r["normalized_tokens"]) for r in records]
    lang_groups = Counter(r["language_group"] for r in records)
    tok_tags = Counter(t for r in records for t in r["normalized_lid_tags"])
    switches = [_count_switches(r["normalized_lid_tags"]) for r in records]
    return {
        "samples": len(records),
        "mean_tokens": round(sum(lengths) / max(1, len(lengths)), 2),
        "min_tokens": min(lengths) if lengths else 0,
        "max_tokens": max(lengths) if lengths else 0,
        "language_groups": dict(lang_groups),
        "token_lid_distribution": dict(tok_tags),
        "total_switch_points": sum(switches),
        "mean_switch_points_per_sample": round(sum(switches) / max(1, len(switches)), 3),
    }


def run_sentiment_sanity(train_recs: List[dict], test_recs: List[dict]) -> dict:
    x_tr = [r["normalized_text"] for r in train_recs]
    y_tr = [r["sentiment"] for r in train_recs]
    x_te = [r["normalized_text"] for r in test_recs]
    y_te = [r["sentiment"] for r in test_recs]

    maj = DummyClassifier(strategy="most_frequent")
    maj.fit(x_tr, y_tr)
    pred_maj = maj.predict(x_te)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(vec.fit_transform(x_tr), y_tr)
    pred_lr = clf.predict(vec.transform(x_te))

    return {
        "train_size": len(x_tr),
        "test_size": len(x_te),
        "majority_baseline": {
            "accuracy": round(float(accuracy_score(y_te, pred_maj)), 4),
            "macro_f1": round(float(f1_score(y_te, pred_maj, average="macro", zero_division=0)), 4),
        },
        "tfidf_logreg": {
            "accuracy": round(float(accuracy_score(y_te, pred_lr)), 4),
            "macro_f1": round(float(f1_score(y_te, pred_lr, average="macro", zero_division=0)), 4),
            "report": classification_report(y_te, pred_lr, output_dict=True, zero_division=0),
        },
    }


def generate_plots(lid_train: List[dict], sent_train: List[dict], both_all: List[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sequence length distribution (LID vs Sentiment)
    plt.figure(figsize=(8, 4.5))
    plt.hist([len(r["normalized_tokens"]) for r in lid_train], bins=25, alpha=0.65, label="LID Train (CS + Real Arabizi)")
    plt.hist([len(r["normalized_tokens"]) for r in sent_train], bins=25, alpha=0.65, label="Sentiment Train (ArSarcasm-v2)")
    plt.title("Token Length Distribution Across Corpora")
    plt.xlabel("Tokens per Sample")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "length_distribution.png", dpi=150)
    plt.close()

    # 2. Token LID label balance (LID Train + Self-Annotated)
    lid_counts = Counter(t for r in lid_train for t in r["normalized_lid_tags"])
    both_counts = Counter(t for r in both_all for t in r["normalized_lid_tags"])
    labels = ["AR", "EN", "OTHER_NE"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(labels, [lid_counts[k] for k in labels], color=["#0d9488", "#2563eb", "#64748b"])
    axes[0].set_title("LID Train Token Distribution")
    axes[0].set_ylabel("Token Count")
    axes[1].bar(labels, [both_counts[k] for k in labels], color=["#0d9488", "#2563eb", "#64748b"])
    axes[1].set_title("Self-Annotated Token Distribution")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lid_token_balance.png", dpi=150)
    plt.close()

    # 3. Sentiment class distribution (Public Gold vs Self-Annotated)
    s_labels = ["Positive", "Negative", "Neutral"]
    s_pub = Counter(r["sentiment"] for r in sent_train)
    s_both = Counter(r["sentiment"] for r in both_all)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(s_labels, [s_pub[k] for k in s_labels], color=["#16a34a", "#dc2626", "#64748b"])
    axes[0].set_title("Public Gold Sentiment (Train)")
    axes[0].set_ylabel("Sample Count")
    axes[1].bar(s_labels, [s_both[k] for k in s_labels], color=["#16a34a", "#dc2626", "#64748b"])
    axes[1].set_title("Self-Annotated Sample Sentiment")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "sentiment_balance.png", dpi=150)
    plt.close()

    # 4. Switch-point density histogram on LID Train
    switches = [_count_switches(r["normalized_lid_tags"]) for r in lid_train]
    sw_counts = Counter(switches)
    xs = sorted(sw_counts.keys())[:10]
    plt.figure(figsize=(7.5, 4))
    plt.bar([str(x) for x in xs], [sw_counts[x] for x in xs], color="#4338ca")
    plt.title("Within-Sentence Language Switch Points (LID Train)")
    plt.xlabel("AR <-> EN Switch Count per Sentence")
    plt.ylabel("Sentences")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "switch_points_distribution.png", dpi=150)
    plt.close()


def main() -> None:
    lid_tr = read_jsonl(PROCESSED_DIR / "lid_train.jsonl")
    sent_tr = read_jsonl(PROCESSED_DIR / "sent_train.jsonl")
    sent_te = read_jsonl(PROCESSED_DIR / "sent_test.jsonl")
    both_all = read_jsonl(ROOT / "data" / "self_annotated" / "sample.jsonl")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "lid_train": summarize_corpus(lid_tr),
        "sent_train": summarize_corpus(sent_tr),
        "self_annotated": summarize_corpus(both_all),
        "sentiment_sanity_benchmark": run_sentiment_sanity(sent_tr, sent_te),
    }
    with open(OUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    generate_plots(lid_tr, sent_tr, both_all)
    print("[EDA] Summary and charts saved to", OUT_DIR)
    print("[SANITY] Public Sentiment test:", summary["sentiment_sanity_benchmark"]["tfidf_logreg"]["accuracy"], "macro_f1:", summary["sentiment_sanity_benchmark"]["tfidf_logreg"]["macro_f1"])


if __name__ == "__main__":
    main()
