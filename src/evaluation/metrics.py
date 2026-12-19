"""Metrics and code-switching / dialect / script error-analysis utilities for M5."""

import re
from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LID_LABELS = ["AR", "EN", "OTHER_NE"]
SENT_LABELS = ["Positive", "Negative", "Neutral"]


def compute_classification_summary(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> Dict[str, object]:
    """Compute Accuracy, Macro-F1, Weighted-F1, per-class metrics, and Confusion Matrix."""
    rep = classification_report(y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    per_class = {
        lbl: {
            "precision": round(float(rep[lbl]["precision"]), 4),
            "recall": round(float(rep[lbl]["recall"]), 4),
            "f1": round(float(rep[lbl]["f1-score"]), 4),
            "support": int(rep[lbl]["support"]),
        }
        for lbl in labels
    }
    return {
        "samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=list(labels), zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", labels=list(labels), zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
    }


def _is_switch_adjacent(gold_tags: Sequence[str], idx: int) -> bool:
    """Return True if token idx sits at an AR<->EN code-switching boundary."""
    cur = gold_tags[idx]
    if cur not in {"AR", "EN"}:
        return False
    prev_lang = next((gold_tags[j] for j in range(idx - 1, -1, -1) if gold_tags[j] in {"AR", "EN"}), None)
    next_lang = next((gold_tags[j] for j in range(idx + 1, len(gold_tags)) if gold_tags[j] in {"AR", "EN"}), None)
    return (prev_lang is not None and prev_lang != cur) or (next_lang is not None and next_lang != cur)


def compute_switch_point_breakdown(records: Sequence[dict]) -> Dict[str, dict]:
    """Compare token LID Macro-F1 and Accuracy at switch boundaries vs. non-switch tokens."""
    buckets: Dict[str, Dict[str, List[str]]] = {
        "Switch-Boundary Tokens": {"y": [], "p": []},
        "Within-Span (Non-Switch) Tokens": {"y": [], "p": []},
        "Mixed Sentences": {"y": [], "p": []},
        "Monolingual Sentences": {"y": [], "p": []},
    }

    for rec in records:
        gold = rec["gold_lid_tags"]
        pred = rec["predicted_lid_tags"]
        lang_set = {g for g in gold if g in {"AR", "EN"}}
        sent_bucket = "Mixed Sentences" if len(lang_set) > 1 else "Monolingual Sentences"

        for idx, (g, p) in enumerate(zip(gold, pred)):
            if g not in LID_LABELS:
                continue
            tok_bucket = "Switch-Boundary Tokens" if _is_switch_adjacent(gold, idx) else "Within-Span (Non-Switch) Tokens"
            buckets[tok_bucket]["y"].append(g)
            buckets[tok_bucket]["p"].append(p)
            buckets[sent_bucket]["y"].append(g)
            buckets[sent_bucket]["p"].append(p)

    summary = {}
    for name, data in buckets.items():
        if data["y"]:
            summary[name] = {
                "tokens": len(data["y"]),
                "accuracy": round(float(accuracy_score(data["y"], data["p"])), 4),
                "macro_f1": round(float(f1_score(data["y"], data["p"], average="macro", labels=LID_LABELS, zero_division=0)), 4),
            }
        else:
            summary[name] = {"tokens": 0, "accuracy": 0.0, "macro_f1": 0.0}
    return summary


def compute_script_breakdown(records: Sequence[dict]) -> Dict[str, dict]:
    """Break down LID token accuracy & Macro-F1 by sentence script category."""
    buckets: Dict[str, Dict[str, List[str]]] = {
        "Arabic Script Only": {"y": [], "p": []},
        "Franco / Latin AR": {"y": [], "p": []},
        "Mixed AR+EN": {"y": [], "p": []},
    }
    for rec in records:
        txt = rec.get("raw_text", "")
        has_ar = bool(re.search(r"[\u0600-\u06FF]", txt))
        has_lat = bool(re.search(r"[A-Za-z]", txt))
        cat = "Mixed AR+EN" if (has_ar and has_lat) else ("Arabic Script Only" if has_ar else "Franco / Latin AR")
        for g, p in zip(rec["gold_lid_tags"], rec["predicted_lid_tags"]):
            if g in LID_LABELS:
                buckets[cat]["y"].append(g)
                buckets[cat]["p"].append(p)

    out = {}
    for cat, data in buckets.items():
        if data["y"]:
            out[cat] = {
                "tokens": len(data["y"]),
                "accuracy": round(float(accuracy_score(data["y"], data["p"])), 4),
                "macro_f1": round(float(f1_score(data["y"], data["p"], average="macro", labels=LID_LABELS, zero_division=0)), 4),
            }
    return out


def compute_dialect_breakdown(records: Sequence[dict]) -> Dict[str, dict]:
    """Break down Sentiment accuracy & Macro-F1 across gold dialect labels (e.g., egypt, msa, gulf, levant, magreb)."""
    buckets: Dict[str, Dict[str, List[str]]] = {}
    for rec in records:
        g = rec.get("gold_sentiment")
        p = rec.get("predicted_sentiment")
        if g not in SENT_LABELS:
            continue
        dial = str(rec.get("dialect") or "unknown").lower()
        buckets.setdefault(dial, {"y": [], "p": []})
        buckets[dial]["y"].append(g)
        buckets[dial]["p"].append(p)

    out = {}
    for dial, data in sorted(buckets.items()):
        out[dial] = {
            "samples": len(data["y"]),
            "accuracy": round(float(accuracy_score(data["y"], data["p"])), 4),
            "macro_f1": round(float(f1_score(data["y"], data["p"], average="macro", labels=SENT_LABELS, zero_division=0)), 4),
        }
    return out
