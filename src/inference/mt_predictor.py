"""M4 MultitaskPredictor implementing the shared BasePredictor contract and JSONL export."""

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
from src.models.multitask import MultitaskCollator, MultitaskModel, MultitaskRawDataset, prepare_sentiment_tokens

ID_TO_LID: Dict[int, str] = {0: "AR", 1: "EN", 2: "OTHER_NE"}
ID_TO_SENT: Dict[int, str] = {0: "Positive", 1: "Negative", 2: "Neutral"}


class MultitaskPredictor(BasePredictor):
    """Unified predictor for Model 3 supporting LID, Sentiment, and Joint inference."""

    model_name: str = "xlmr_multitask"

    def __init__(
        self,
        checkpoint_dir: Union[str, Path] = "checkpoints/multitask_best",
        device: Optional[str] = None,
        normalize: bool = True,
        max_length: int = 128,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.normalize = normalize
        self.max_length = max_length

        ckpt_path = Path(checkpoint_dir)
        self.model = MultitaskModel.load_checkpoint(
            ckpt_path, device=self.device, pretrained_backbone=False
        )
        self.model.eval()

        tok_source = ckpt_path if (ckpt_path / "tokenizer_config.json").exists() else self.model.shared_encoder.backbone_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(tok_source)

    def _encode_tokens(self, tokens: List[str]):
        safe_tokens = tokens if tokens else [""]
        encoded = self.tokenizer(
            safe_tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        word_ids = encoded.word_ids(batch_index=0)
        return (
            encoded["input_ids"].to(self.device),
            encoded["attention_mask"].to(self.device),
            word_ids,
        )

    def _extract_word_tags(
        self, lid_logits: torch.Tensor, word_ids: List[Optional[int]], num_tokens: int
    ) -> List[str]:
        preds = lid_logits.argmax(dim=-1)[0].cpu().tolist()
        tags = ["OTHER_NE"] * num_tokens
        prev_word_id: Optional[int] = None
        for pos, w_id in enumerate(word_ids):
            if w_id is None:
                continue
            if w_id != prev_word_id and w_id < num_tokens:
                tags[w_id] = ID_TO_LID.get(preds[pos], "OTHER_NE")
            prev_word_id = w_id
        return tags

    @torch.no_grad()
    def predict_tokens(self, tokens: List[str]) -> List[str]:
        """Predict one LID tag ('AR', 'EN', 'OTHER_NE') per input token."""
        if not tokens:
            return []
        input_ids, attention_mask, word_ids = self._encode_tokens(tokens)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, task="lid")
        return self._extract_word_tags(out["lid_logits"], word_ids, len(tokens))

    @torch.no_grad()
    def predict_sentiment(self, text: str) -> str:
        """Predict sentence sentiment ('Positive', 'Negative', 'Neutral')."""
        norm = normalize_arabic(text) if self.normalize else str(text)
        tokens = tokenize(norm)
        if self.model.model_config.get("clean_sentiment_tokens", False):
            tokens = prepare_sentiment_tokens(tokens)
        if not tokens:
            return "Neutral"
        input_ids, attention_mask, _ = self._encode_tokens(tokens)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, task="sent")
        pred_id = int(out["sent_logits"].argmax(dim=-1)[0].item())
        return ID_TO_SENT.get(pred_id, "Neutral")

    @torch.no_grad()
    def predict(self, text: str) -> PredictionResult:
        """Run joint LID + Sentiment prediction in a single shared-encoder pass."""
        raw_text = str(text)
        raw_tokens = tokenize(raw_text)
        norm = normalize_arabic(raw_text) if self.normalize else raw_text
        tokens = tokenize(norm)

        if not tokens:
            return PredictionResult(
                raw_text=raw_text,
                tokens=[],
                lid_tags=[],
                normalized_text=norm,
                sentiment="Neutral",
                metadata={"model": self.model_name, "normalization_enabled": self.normalize},
            )

        input_ids, attention_mask, word_ids = self._encode_tokens(tokens)
        use_clean_sent = bool(self.model.model_config.get("clean_sentiment_tokens", False))
        s_tokens = prepare_sentiment_tokens(tokens) if use_clean_sent else tokens
        if use_clean_sent and s_tokens != tokens:
            lid_out = self.model(input_ids=input_ids, attention_mask=attention_mask, task="lid")
            lid_tags = self._extract_word_tags(lid_out["lid_logits"], word_ids, len(tokens))
            s_ids, s_mask, _ = self._encode_tokens(s_tokens)
            sent_out = self.model(input_ids=s_ids, attention_mask=s_mask, task="sent")
            sent_id = int(sent_out["sent_logits"].argmax(dim=-1)[0].item())
        else:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, task="both")
            lid_tags = self._extract_word_tags(out["lid_logits"], word_ids, len(tokens))
            sent_id = int(out["sent_logits"].argmax(dim=-1)[0].item())
        sentiment = ID_TO_SENT.get(sent_id, "Neutral")

        return PredictionResult(
            raw_text=raw_text,
            tokens=tokens,
            lid_tags=lid_tags,
            normalized_text=norm,
            sentiment=sentiment,
            metadata={
                "model": self.model_name,
                "normalization_enabled": self.normalize,
                "raw_tokens": raw_tokens,
            },
        )


def export_split_predictions(
    predictor: MultitaskPredictor,
    out_dir: Union[str, Path] = "predictions",
    batch_size: int = 32,
    text_view: str = "normalized",
) -> None:
    """Export standardized JSONL predictions for val/test LID and Sentiment splits."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    collator = MultitaskCollator(predictor.tokenizer, max_length=predictor.max_length)

    lid_jobs = {
        "mt_lid_val.jsonl": ("data/processed/lid_val.jsonl", "lid"),
        "mt_lid_test.jsonl": ("data/processed/lid_test.jsonl", "lid"),
        "mt_lid_franco_test.jsonl": ("data/processed/lid_franco_test.jsonl", "lid"),
        "mt_lid_both_test.jsonl": ("data/processed/both_test.jsonl", "both"),
    }
    for fname, (src, task_name) in lid_jobs.items():
        if not Path(src).exists():
            print(f"[WARN] Missing {src}; skipping {fname}")
            continue
        ds = MultitaskRawDataset(src, task=task_name, text_view=text_view)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
        target = out_path / fname
        count = 0
        with target.open("w", encoding="utf-8") as f, torch.no_grad():
            for batch in loader:
                out = predictor.model(
                    input_ids=batch["input_ids"].to(predictor.device),
                    attention_mask=batch["attention_mask"].to(predictor.device),
                    task="lid",
                )
                preds = out["lid_logits"].argmax(dim=-1).cpu()
                for i, tokens in enumerate(batch["tokens"]):
                    n = len(tokens)
                    pred_tags = ["OTHER_NE"] * n
                    gold_tags = ["IGNORE"] * n
                    prev_w: Optional[int] = None
                    for pos, w_id in enumerate(batch["word_ids"][i]):
                        if w_id is None:
                            continue
                        if w_id != prev_w and w_id < n:
                            pred_tags[w_id] = ID_TO_LID[int(preds[i, pos].item())]
                            g = int(batch["lid_labels"][i, pos].item())
                            gold_tags[w_id] = ID_TO_LID[g] if g >= 0 else "IGNORE"
                        prev_w = w_id
                    f.write(
                        json.dumps(
                            {
                                "id": batch["ids"][i],
                                "raw_text": batch["raw_text"][i],
                                "normalized_text": batch["normalized_text"][i],
                                "tokens": tokens,
                                "predicted_lid_tags": pred_tags,
                                "gold_lid_tags": gold_tags,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    count += 1
        print(f"Exported {target}: {count} records")

    clean_sent = bool(predictor.model.model_config.get("clean_sentiment_tokens", False))
    sent_jobs = {
        "mt_sent_val.jsonl": ("data/processed/sent_val.jsonl", "sent"),
        "mt_sent_test.jsonl": ("data/processed/sent_test.jsonl", "sent"),
        "mt_sent_both_test.jsonl": ("data/processed/both_test.jsonl", "both"),
    }
    for fname, (src, task_name) in sent_jobs.items():
        if not Path(src).exists():
            print(f"[WARN] Missing {src}; skipping {fname}")
            continue
        raw_rows = {r["id"]: r for r in read_jsonl(src)}
        ds = MultitaskRawDataset(src, task=task_name, text_view=text_view, clean_sentiment_tokens=(clean_sent and task_name == "sent"))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
        target = out_path / fname
        count = 0
        with target.open("w", encoding="utf-8") as f, torch.no_grad():
            for batch in loader:
                out = predictor.model(
                    input_ids=batch["input_ids"].to(predictor.device),
                    attention_mask=batch["attention_mask"].to(predictor.device),
                    task="sent",
                )
                preds = out["sent_logits"].argmax(dim=-1).cpu().tolist()
                golds = batch["sentiment_labels"].tolist()
                for i, rid in enumerate(batch["ids"]):
                    orig = raw_rows.get(rid, {})
                    f.write(
                        json.dumps(
                            {
                                "id": rid,
                                "raw_text": batch["raw_text"][i],
                                "normalized_text": batch["normalized_text"][i],
                                "predicted_sentiment": ID_TO_SENT[preds[i]],
                                "gold_sentiment": ID_TO_SENT[golds[i]] if golds[i] >= 0 else "IGNORE",
                                "dialect": orig.get("dialect"),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    count += 1
        print(f"Exported {target}: {count} records")


def main() -> None:
    ap = argparse.ArgumentParser(description="MultitaskPredictor CLI & Prediction Export")
    ap.add_argument("--checkpoint-dir", default="checkpoints/multitask_best")
    ap.add_argument("--output-dir", default="predictions")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--text-view", choices=["raw", "normalized"], default="normalized")
    ap.add_argument("--text", type=str, default=None, help="Run single-sentence prediction")
    ap.add_argument("--export", action="store_true", help="Export val/test JSONL predictions")
    args = ap.parse_args()

    predictor = MultitaskPredictor(
        checkpoint_dir=args.checkpoint_dir,
        normalize=(args.text_view == "normalized"),
    )
    if args.text is not None:
        res = predictor.predict(args.text)
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    if args.export:
        export_split_predictions(
            predictor,
            out_dir=args.output_dir,
            batch_size=args.batch_size,
            text_view=args.text_view,
        )


if __name__ == "__main__":
    main()
