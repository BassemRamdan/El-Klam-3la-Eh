"""Unified M5 evaluation suite, confusion matrices, error analysis, and Vercel dashboard data export."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

from src.data.loaders import load_vocab, read_jsonl
from src.evaluation.confusion import save_confusion_matrix_png
from src.evaluation.metrics import (
    LID_LABELS,
    SENT_LABELS,
    compute_classification_summary,
    compute_dialect_breakdown,
    compute_script_breakdown,
    compute_switch_point_breakdown,
)
from src.models.scratch import ScratchTransformerTagger


def _flatten_lid(records: List[dict]):
    ys, ps = [], []
    for r in records:
        for g, p in zip(r["gold_lid_tags"], r["predicted_lid_tags"]):
            if g in LID_LABELS:
                ys.append(g)
                ps.append(p)
    return ys, ps


def _flatten_sent(records: List[dict]):
    ys, ps = [], []
    for r in records:
        g = r.get("gold_sentiment")
        p = r.get("predicted_sentiment")
        if g in SENT_LABELS:
            ys.append(g)
            ps.append(p)
    return ys, ps


def _count_scratch_params() -> int:
    wv = load_vocab("data/vocab/word_vocabulary.txt")
    ckpt = torch.load("checkpoints/scratch_best.pt", map_location="cpu", weights_only=False)
    mc = ckpt["model_config"]
    m = ScratchTransformerTagger(len(wv), d_model=mc["d_model"], num_heads=mc["num_heads"], num_layers=mc["num_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"], max_len=mc["max_len"])
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def _compute_eda_distributions() -> Dict[str, Any]:
    """Export real length, switch-point, and sentiment distributions for interactive frontend SVG charts."""
    from collections import Counter
    from src.data.eda import _count_switches

    lid_tr = read_jsonl("data/processed/lid_train.jsonl")
    sent_tr = read_jsonl("data/processed/sent_train.jsonl")
    sent_te = read_jsonl("data/processed/sent_test.jsonl")
    both_all = read_jsonl("data/self_annotated/sample.jsonl")

    bins = [(1, 5, "1-5"), (6, 10, "6-10"), (11, 15, "11-15"), (16, 20, "16-20"), (21, 30, "21-30"), (31, 999, "31+")]
    lid_lens = [len(r["normalized_tokens"]) for r in lid_tr]
    sent_lens = [len(r["normalized_tokens"]) for r in sent_tr]
    length_hist = [
        {
            "bucket": lbl,
            "lid_train": sum(1 for x in lid_lens if lo <= x <= hi),
            "sent_train": sum(1 for x in sent_lens if lo <= x <= hi),
        }
        for lo, hi, lbl in bins
    ]

    sw_counts = Counter(_count_switches(r["normalized_lid_tags"]) for r in lid_tr)
    switch_hist = [{"switches": f"{k}" if k < 6 else "6+", "count": sum(v for kk, v in sw_counts.items() if (kk == k if k < 6 else kk >= 6))} for k in range(7)]

    tr_s = Counter(r["sentiment"] for r in sent_tr)
    te_s = Counter(r["sentiment"] for r in sent_te)
    bo_s = Counter(r["sentiment"] for r in both_all)
    sent_balance = [
        {"label": lbl, "sent_train": tr_s.get(lbl, 0), "sent_test": te_s.get(lbl, 0), "self_annotated": bo_s.get(lbl, 0)}
        for lbl in SENT_LABELS
    ]
    return {"length_hist": length_hist, "switch_hist": switch_hist, "sent_balance": sent_balance}


def _build_weighting_search() -> List[dict]:
    """Collect every named Model 3 run summary into weighting_search.csv."""
    runs = [
        Path("outputs/multitask/last_run_summary.csv"),
        Path("outputs/multitask/joint_balanced_05_15_summary.csv"),
        Path("outputs/multitask/joint_uncertainty_summary.csv"),
    ]
    rows: List[dict] = []
    for p in runs:
        if p.exists():
            row = list(csv.DictReader(p.open(encoding="utf-8")))[0]
            rows.append({k: row[k] for k in ["experiment_id", "weighting_strategy", "lambda_lid", "lambda_sent", "sampling_strategy", "sampling_ratio", "epochs", "lid_token_f1", "sent_macro_f1", "combined_score", "training_time_sec", "best_epoch"]})
    if rows:
        with Path("outputs/multitask/weighting_search.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    return rows


def main() -> None:
    comp_dir = Path("outputs/comparison")
    cm_dir = comp_dir / "confusion_matrices"
    analysis_dir = Path("outputs/analysis")
    comp_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load prediction files for all 3 models
    specs = [
        ("Model 1: Scratch Transformer", "scratch", "predictions/scratch_lid_test.jsonl", "predictions/scratch_lid_franco_test.jsonl", "predictions/scratch_lid_both_test.jsonl", None, None),
        ("Model 2: Separate AraBERTv02-Large-Twitter", "hf", "predictions/hf_lid_test.jsonl", "predictions/hf_lid_franco_test.jsonl", "predictions/hf_lid_both_test.jsonl", "predictions/hf_sent_test.jsonl", "predictions/hf_sent_both_test.jsonl"),
        ("Model 3: Joint Multitask (+ Dialect)", "mt", "predictions/mt_lid_test.jsonl", "predictions/mt_lid_franco_test.jsonl", "predictions/mt_lid_both_test.jsonl", "predictions/mt_sent_test.jsonl", "predictions/mt_sent_both_test.jsonl"),
    ]

    model_summaries: Dict[str, Any] = {}
    comp_rows: List[dict] = []
    switch_rows: List[dict] = []
    script_rows: List[dict] = []
    dialect_rows: List[dict] = []

    hf_summary = json.loads(Path("outputs/hf/summary.json").read_text(encoding="utf-8")) if Path("outputs/hf/summary.json").exists() else []
    hf_by_task = {r["task"]: r for r in hf_summary}
    mt_summary = list(csv.DictReader(Path("outputs/multitask/last_run_summary.csv").open(encoding="utf-8")))[0] if Path("outputs/multitask/last_run_summary.csv").exists() else {}
    scratch_params = _count_scratch_params() if Path("checkpoints/scratch_best.pt").exists() else "NA"

    for label, key, lid_te_p, lid_fr_p, lid_bo_p, sent_te_p, sent_bo_p in specs:
        entry: Dict[str, Any] = {"name": label, "key": key}
        if lid_te_p and Path(lid_te_p).exists():
            recs = read_jsonl(lid_te_p)
            ys, ps = _flatten_lid(recs)
            res = compute_classification_summary(ys, ps, LID_LABELS)
            entry["lid_test"] = res
            save_confusion_matrix_png(res["confusion_matrix"], LID_LABELS, f"{label} — LID Test", cm_dir / f"{key}_lid_test.png")
            for cat, stats in compute_switch_point_breakdown(recs).items():
                switch_rows.append({"model": label, "split": "lid_test", "category": cat, **stats})
            for sc, stats in compute_script_breakdown(recs).items():
                script_rows.append({"model": label, "split": "lid_test", "script": sc, **stats})

        if lid_fr_p and Path(lid_fr_p).exists():
            recs = read_jsonl(lid_fr_p)
            ys, ps = _flatten_lid(recs)
            res = compute_classification_summary(ys, ps, LID_LABELS)
            entry["lid_franco_test"] = res
            save_confusion_matrix_png(res["confusion_matrix"], LID_LABELS, f"{label} — Franco Test", cm_dir / f"{key}_franco_test.png")

        if lid_bo_p and Path(lid_bo_p).exists():
            recs = read_jsonl(lid_bo_p)
            ys, ps = _flatten_lid(recs)
            entry["both_lid_test"] = compute_classification_summary(ys, ps, LID_LABELS)

        if sent_te_p and Path(sent_te_p).exists():
            recs = read_jsonl(sent_te_p)
            ys, ps = _flatten_sent(recs)
            res = compute_classification_summary(ys, ps, SENT_LABELS)
            entry["sent_test"] = res
            save_confusion_matrix_png(res["confusion_matrix"], SENT_LABELS, f"{label} — Sentiment Test", cm_dir / f"{key}_sent_test.png", cmap="GnBu" if key == "mt" else "Blues")
            for dial, stats in compute_dialect_breakdown(recs).items():
                dialect_rows.append({"model": label, "dialect": dial, **stats})

        if sent_bo_p and Path(sent_bo_p).exists():
            recs = read_jsonl(sent_bo_p)
            ys, ps = _flatten_sent(recs)
            entry["both_sent_test"] = compute_classification_summary(ys, ps, SENT_LABELS)

        if key == "scratch":
            params = scratch_params
            train_sec = "NA"
        elif key == "hf":
            params = sum(int(hf_by_task[t]["trainable_params"]) for t in ("lid", "sent") if t in hf_by_task) or "NA"
            train_sec = round(sum(float(hf_by_task[t]["training_time_sec"]) for t in ("lid", "sent") if t in hf_by_task), 2) if hf_by_task else "NA"
        else:
            params = int(float(mt_summary["param_count"])) if mt_summary.get("param_count") else "NA"
            train_sec = mt_summary.get("training_time_sec", "NA")

        entry["trainable_params"] = params
        entry["training_time_sec"] = train_sec
        model_summaries[key] = entry

        comp_rows.append({
            "model": label,
            "lid_test_acc": entry.get("lid_test", {}).get("accuracy", "NA"),
            "lid_test_macro_f1": entry.get("lid_test", {}).get("macro_f1", "NA"),
            "franco_test_macro_f1": entry.get("lid_franco_test", {}).get("macro_f1", "NA"),
            "both_test_lid_f1": entry.get("both_lid_test", {}).get("macro_f1", "NA"),
            "sent_test_acc": entry.get("sent_test", {}).get("accuracy", "NA"),
            "sent_test_macro_f1": entry.get("sent_test", {}).get("macro_f1", "NA"),
            "both_test_sent_f1": entry.get("both_sent_test", {}).get("macro_f1", "NA"),
            "trainable_params": params,
            "training_time_sec": train_sec,
        })

    def _write_csv(path: Path, rows: List[dict]) -> None:
        if rows:
            with path.open("w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)

    _write_csv(comp_dir / "model_comparison.csv", comp_rows)
    _write_csv(analysis_dir / "switch_point_table.csv", switch_rows)
    _write_csv(analysis_dir / "script_error_table.csv", script_rows)
    _write_csv(analysis_dir / "dialect_error_table.csv", dialect_rows)

    # Also update outputs/multitask/comparison_vs_separate.csv cleanly
    if "hf" in model_summaries and "mt" in model_summaries:
        hf_lid_f1 = model_summaries["hf"].get("lid_test", {}).get("macro_f1", 0.0)
        hf_sent_f1 = model_summaries["hf"].get("sent_test", {}).get("macro_f1", 0.0)
        mt_lid_f1 = model_summaries["mt"].get("lid_test", {}).get("macro_f1", 0.0)
        mt_sent_f1 = model_summaries["mt"].get("sent_test", {}).get("macro_f1", 0.0)
        vs_rows = [
            {
                "model": "Model1_Scratch_Transformer_M2",
                "lid_token_f1": model_summaries["scratch"].get("lid_test", {}).get("macro_f1", "NA"),
                "sent_macro_f1": "NA",
                "trainable_params": model_summaries["scratch"]["trainable_params"],
                "notes": "From-scratch encoder-only LID baseline",
            },
            {
                "model": "Model2_Separate_AraBERT_Large_M3",
                "lid_token_f1": hf_lid_f1,
                "sent_macro_f1": hf_sent_f1,
                "trainable_params": model_summaries["hf"]["trainable_params"],
                "notes": "Two independent aubmindlab/bert-large-arabertv02-twitter backbones (LID + Sentiment)",
            },
            {
                "model": "Model3_Joint_Multitask_Dialect_M4",
                "lid_token_f1": mt_lid_f1,
                "sent_macro_f1": mt_sent_f1,
                "trainable_params": model_summaries["mt"]["trainable_params"],
                "notes": f"1 shared AraBERTv02-Large-Twitter encoder + Dialect Aux Head (~50% fewer trainable params); delta LID={mt_lid_f1 - hf_lid_f1:+.4f}, Sent={mt_sent_f1 - hf_sent_f1:+.4f}",
            },
        ]
        _write_csv(Path("outputs/multitask/comparison_vs_separate.csv"), vs_rows)

    # Qualitative examples
    qual_lines = ["# Qualitative Error Analysis Examples (M5)\n"]
    for label, p in [("Model 1 Scratch Franco Errors", "predictions/scratch_lid_franco_test.jsonl"), ("Model 3 Multitask Franco Errors", "predictions/mt_lid_franco_test.jsonl")]:
        if Path(p).exists():
            qual_lines.append(f"## {label}\n")
            cnt = 0
            for r in read_jsonl(p):
                diffs = [f"`{t}` (gold={g}, pred={pr})" for t, g, pr in zip(r["tokens"], r["gold_lid_tags"], r["predicted_lid_tags"]) if g in LID_LABELS and g != pr]
                if diffs:
                    qual_lines.append(f"- **{r['id']}**: `{r['raw_text']}` -> Errors: {', '.join(diffs)}\n")
                    cnt += 1
                    if cnt >= 6:
                        break
    (analysis_dir / "qualitative_examples.md").write_text("\n".join(qual_lines), encoding="utf-8")

    # Export complete dashboard JSON for Vercel web/public/data/m5_dashboard_data.json
    sample_explorer = []
    if Path("predictions/scratch_lid_both_test.jsonl").exists() and Path("predictions/hf_lid_both_test.jsonl").exists() and Path("predictions/mt_lid_both_test.jsonl").exists():
        sc_b = {r["id"]: r for r in read_jsonl("predictions/scratch_lid_both_test.jsonl")}
        hf_b = {r["id"]: r for r in read_jsonl("predictions/hf_lid_both_test.jsonl")}
        mt_b = {r["id"]: r for r in read_jsonl("predictions/mt_lid_both_test.jsonl")}
        hf_sb = {r["id"]: r for r in read_jsonl("predictions/hf_sent_both_test.jsonl")} if Path("predictions/hf_sent_both_test.jsonl").exists() else {}
        mt_sb = {r["id"]: r for r in read_jsonl("predictions/mt_sent_both_test.jsonl")} if Path("predictions/mt_sent_both_test.jsonl").exists() else {}
        for rid, rec in sc_b.items():
            sample_explorer.append({
                "id": rid,
                "split": "both_test",
                "raw_text": rec["raw_text"],
                "normalized_text": rec["normalized_text"],
                "tokens": rec["tokens"],
                "gold_lid": rec["gold_lid_tags"],
                "scratch_lid": rec["predicted_lid_tags"],
                "hf_lid": hf_b.get(rid, {}).get("predicted_lid_tags", []),
                "mt_lid": mt_b.get(rid, {}).get("predicted_lid_tags", []),
                "gold_sentiment": hf_sb.get(rid, {}).get("gold_sentiment"),
                "hf_sentiment": hf_sb.get(rid, {}).get("predicted_sentiment"),
                "mt_sentiment": mt_sb.get(rid, {}).get("predicted_sentiment"),
            })

    # Add held-out Franco & Sentiment examples too
    if Path("predictions/mt_lid_franco_test.jsonl").exists():
        sc_fr = {r["id"]: r for r in read_jsonl("predictions/scratch_lid_franco_test.jsonl")} if Path("predictions/scratch_lid_franco_test.jsonl").exists() else {}
        hf_fr = {r["id"]: r for r in read_jsonl("predictions/hf_lid_franco_test.jsonl")} if Path("predictions/hf_lid_franco_test.jsonl").exists() else {}
        for rec in read_jsonl("predictions/mt_lid_franco_test.jsonl")[:25]:
            rid = rec["id"]
            sample_explorer.append({
                "id": rid,
                "split": "lid_franco_test",
                "raw_text": rec["raw_text"],
                "normalized_text": rec["normalized_text"],
                "tokens": rec["tokens"],
                "gold_lid": rec["gold_lid_tags"],
                "scratch_lid": sc_fr.get(rid, {}).get("predicted_lid_tags", []),
                "hf_lid": hf_fr.get(rid, {}).get("predicted_lid_tags", []),
                "mt_lid": rec["predicted_lid_tags"],
                "gold_sentiment": None,
                "hf_sentiment": None,
                "mt_sentiment": None,
            })

    dashboard = {
        "eda": json.loads(Path("outputs/eda/eda_summary.json").read_text(encoding="utf-8")) if Path("outputs/eda/eda_summary.json").exists() else {},
        "eda_distributions": _compute_eda_distributions(),
        "unk_report": json.loads(Path("data/vocab/unk_rate_report.json").read_text(encoding="utf-8")) if Path("data/vocab/unk_rate_report.json").exists() else {},
        "model_comparison": comp_rows,
        "model_details": model_summaries,
        "ablations": pd.read_csv("outputs/ablations/ablation_table.csv").to_dict(orient="records") if Path("outputs/ablations/ablation_table.csv").exists() else [],
        "subword_stats": pd.read_csv("outputs/hf/tokenization_stats.csv").to_dict(orient="records") if Path("outputs/hf/tokenization_stats.csv").exists() else [],
        "switch_point_analysis": switch_rows,
        "script_error_analysis": script_rows,
        "dialect_error_analysis": dialect_rows,
        "training_curves": {
            "scratch": pd.read_csv("outputs/scratch/training_history.csv").to_dict(orient="records") if Path("outputs/scratch/training_history.csv").exists() else [],
            "hf_lid": pd.read_csv("outputs/hf/lid_history.csv").to_dict(orient="records") if Path("outputs/hf/lid_history.csv").exists() else [],
            "hf_sent": pd.read_csv("outputs/hf/sent_history.csv").to_dict(orient="records") if Path("outputs/hf/sent_history.csv").exists() else [],
            "multitask": pd.read_csv("outputs/multitask/joint_fixed_history.csv").to_dict(orient="records") if Path("outputs/multitask/joint_fixed_history.csv").exists() else [],
        },
        "weighting_search": _build_weighting_search(),
        "hp_search": pd.read_csv("outputs/scratch/hp_search.csv").to_dict(orient="records") if Path("outputs/scratch/hp_search.csv").exists() else [],
        "sample_explorer": sample_explorer,
    }
    web_data_path = Path("web/public/data/m5_dashboard_data.json")
    web_data_path.parent.mkdir(parents=True, exist_ok=True)
    web_data_path.write_text(json.dumps(dashboard, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[M5 Evaluate] Saved comparison tables, confusion matrices, analysis, and {web_data_path}")


if __name__ == "__main__":
    main()
