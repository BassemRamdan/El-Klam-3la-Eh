"""Model 2 (Separate XLM-R) predictor implementing the shared BasePredictor contract."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.loaders import read_jsonl
from src.data.normalizer import normalize_arabic
from src.data.tokenizer import tokenize
from src.inference.base import BasePredictor, PredictionResult
from src.models.multitask.collator import MultitaskCollator, MultitaskRawDataset, prepare_sentiment_tokens
from src.models.pretrained import HFSentimentClassifier, HFTokenTagger

ID_TO_LID: Dict[int, str] = {0: "AR", 1: "EN", 2: "OTHER_NE"}
ID_TO_SENT: Dict[int, str] = {0: "Positive", 1: "Negative", 2: "Neutral"}


class HFPredictor(BasePredictor):
    """Unified adapter over separate XLM-R LID and Sentiment checkpoints."""

    model_name: str = "xlmr_separate"

    def __init__(
        self,
        lid_checkpoint_dir: Union[str, Path] = "checkpoints/hf_lid_best",
        sent_checkpoint_dir: Union[str, Path] = "checkpoints/hf_sent_best",
        device: Optional[str] = None,
        normalize: bool = True,
        max_length: int = 128,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.normalize = normalize
        self.max_length = max_length

        lid_dir = Path(lid_checkpoint_dir)
        sent_dir = Path(sent_checkpoint_dir)
        self.lid_model = HFTokenTagger.load_checkpoint(lid_dir, device=self.device).eval() if (lid_dir / "model.pt").exists() else None
        self.sent_model = HFSentimentClassifier.load_checkpoint(sent_dir, device=self.device).eval() if (sent_dir / "model.pt").exists() else None

        tok_src = lid_dir if (lid_dir / "tokenizer_config.json").exists() else sent_dir if (sent_dir / "tokenizer_config.json").exists() else "xlm-roberta-base"
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(tok_src)

    def _encode_tokens(self, tokens: List[str]):
        enc = self.tokenizer(
            tokens if tokens else [""],
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device), enc.word_ids(batch_index=0)

    @torch.no_grad()
    def predict_tokens(self, tokens: List[str]) -> List[str]:
        if not tokens or self.lid_model is None:
            return ["OTHER_NE"] * len(tokens)
        input_ids, attn_mask, word_ids = self._encode_tokens(tokens)
        preds = self.lid_model(input_ids, attn_mask)["logits"].argmax(dim=-1)[0].cpu().tolist()
        tags = ["OTHER_NE"] * len(tokens)
        prev_w: Optional[int] = None
        for pos, w_id in enumerate(word_ids):
            if w_id is not None and w_id != prev_w and w_id < len(tokens):
                tags[w_id] = ID_TO_LID.get(preds[pos], "OTHER_NE")
            prev_w = w_id
        return tags

    @torch.no_grad()
    def predict_sentiment(self, text: str) -> Optional[str]:
        if self.sent_model is None:
            return None
        norm = normalize_arabic(text) if self.normalize else str(text)
        tokens = tokenize(norm)
        if self.sent_model.model_config.get("clean_sentiment_tokens", False):
            tokens = prepare_sentiment_tokens(tokens)
        if not tokens:
            return "Neutral"
        input_ids, attn_mask, _ = self._encode_tokens(tokens)
        pred_id = int(self.sent_model(input_ids, attn_mask)["logits"].argmax(dim=-1)[0].item())
        return ID_TO_SENT.get(pred_id, "Neutral")

    @torch.no_grad()
    def predict(self, text: str) -> PredictionResult:
        raw_text = str(text)
        raw_tokens = tokenize(raw_text)
        norm = normalize_arabic(raw_text) if self.normalize else raw_text
        tokens = tokenize(norm)
        tags = self.predict_tokens(tokens)
        sent = self.predict_sentiment(raw_text)
        return PredictionResult(
            raw_text=raw_text,
            tokens=tokens,
            lid_tags=tags,
            normalized_text=norm,
            sentiment=sent,
            metadata={"model": self.model_name, "normalization_enabled": self.normalize, "raw_tokens": raw_tokens},
        )


def export_hf_predictions(predictor: HFPredictor, out_dir: Union[str, Path] = "predictions", batch_size: int = 64, text_view: str = "normalized") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    collator = MultitaskCollator(predictor.tokenizer, max_length=predictor.max_length)

    if predictor.lid_model is not None:
        lid_jobs = {
            "hf_lid_val.jsonl": ("data/processed/lid_val.jsonl", "lid"),
            "hf_lid_test.jsonl": ("data/processed/lid_test.jsonl", "lid"),
            "hf_lid_franco_test.jsonl": ("data/processed/lid_franco_test.jsonl", "lid"),
            "hf_lid_both_test.jsonl": ("data/processed/both_test.jsonl", "both"),
        }
        for fname, (src, task_name) in lid_jobs.items():
            ds = MultitaskRawDataset(src, task=task_name, text_view=text_view)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
            target = out_path / fname
            count = 0
            with target.open("w", encoding="utf-8") as f, torch.no_grad():
                for batch in loader:
                    preds = predictor.lid_model(batch["input_ids"].to(predictor.device), batch["attention_mask"].to(predictor.device))["logits"].argmax(dim=-1).cpu()
                    for i, tokens in enumerate(batch["tokens"]):
                        n = len(tokens)
                        pred_tags, gold_tags = ["OTHER_NE"] * n, ["IGNORE"] * n
                        prev_w: Optional[int] = None
                        for pos, w_id in enumerate(batch["word_ids"][i]):
                            if w_id is not None and w_id != prev_w and w_id < n:
                                pred_tags[w_id] = ID_TO_LID[int(preds[i, pos].item())]
                                g = int(batch["lid_labels"][i, pos].item())
                                gold_tags[w_id] = ID_TO_LID[g] if g >= 0 else "IGNORE"
                            prev_w = w_id
                        f.write(json.dumps({"id": batch["ids"][i], "raw_text": batch["raw_text"][i], "normalized_text": batch["normalized_text"][i], "tokens": tokens, "predicted_lid_tags": pred_tags, "gold_lid_tags": gold_tags}, ensure_ascii=False) + "\n")
                        count += 1
            print(f"Exported {target}: {count} records")

    if predictor.sent_model is not None:
        clean_sent = bool(predictor.sent_model.model_config.get("clean_sentiment_tokens", False))
        sent_jobs = {
            "hf_sent_val.jsonl": ("data/processed/sent_val.jsonl", "sent"),
            "hf_sent_test.jsonl": ("data/processed/sent_test.jsonl", "sent"),
            "hf_sent_both_test.jsonl": ("data/processed/both_test.jsonl", "both"),
        }
        for fname, (src, task_name) in sent_jobs.items():
            raw_rows = {r["id"]: r for r in read_jsonl(src)}
            ds = MultitaskRawDataset(src, task=task_name, text_view=text_view, clean_sentiment_tokens=(clean_sent and task_name == "sent"))
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
            target = out_path / fname
            count = 0
            with target.open("w", encoding="utf-8") as f, torch.no_grad():
                for batch in loader:
                    preds = predictor.sent_model(batch["input_ids"].to(predictor.device), batch["attention_mask"].to(predictor.device))["logits"].argmax(dim=-1).cpu().tolist()
                    golds = batch["sentiment_labels"].tolist()
                    for i, rid in enumerate(batch["ids"]):
                        f.write(json.dumps({"id": rid, "raw_text": batch["raw_text"][i], "normalized_text": batch["normalized_text"][i], "predicted_sentiment": ID_TO_SENT[preds[i]], "gold_sentiment": ID_TO_SENT[golds[i]] if golds[i] >= 0 else "IGNORE", "dialect": raw_rows.get(rid, {}).get("dialect")}, ensure_ascii=False) + "\n")
                        count += 1
            print(f"Exported {target}: {count} records")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lid-checkpoint", default="checkpoints/hf_lid_best")
    ap.add_argument("--sent-checkpoint", default="checkpoints/hf_sent_best")
    ap.add_argument("--text", type=str, default=None)
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    pred = HFPredictor(args.lid_checkpoint, args.sent_checkpoint)
    if args.text:
        print(json.dumps(pred.predict(args.text).to_dict(), ensure_ascii=False, indent=2))
    if args.export:
        export_hf_predictions(pred)


if __name__ == "__main__":
    main()
