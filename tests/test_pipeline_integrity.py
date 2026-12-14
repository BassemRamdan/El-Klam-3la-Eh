"""Data integrity, zero-leakage, schema compliance, and BasePredictor interface checks."""

from pathlib import Path

from src.data.loaders import read_jsonl
from src.inference.base import BasePredictor, PredictionResult

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"


def test_all_expected_artifacts_exist():
    expected = [
        PROCESSED / "lid_train.jsonl",
        PROCESSED / "lid_val.jsonl",
        PROCESSED / "lid_test.jsonl",
        PROCESSED / "lid_external_test.jsonl",
        PROCESSED / "lid_franco_test.jsonl",
        PROCESSED / "sent_train.jsonl",
        PROCESSED / "sent_val.jsonl",
        PROCESSED / "sent_test.jsonl",
        PROCESSED / "both_train.jsonl",
        PROCESSED / "both_val.jsonl",
        PROCESSED / "both_test.jsonl",
        ROOT / "data" / "self_annotated" / "sample.jsonl",
        ROOT / "data" / "stub" / "stub_50.jsonl",
        ROOT / "data" / "vocab" / "word_vocabulary.txt",
        ROOT / "data" / "vocab" / "character_vocabulary.txt",
        ROOT / "data" / "vocab" / "unk_rate_report.json",
        SPLITS / "lid_split_ids.csv",
        SPLITS / "sent_split_ids.csv",
        SPLITS / "both_split_ids.csv",
    ]
    for path in expected:
        assert path.exists(), f"Missing expected artifact: {path}"


def test_zero_cross_split_leakage():
    def keys(fname: str) -> set:
        return {r["normalized_text"].lower() for r in read_jsonl(PROCESSED / fname)}

    lid_tr, lid_va, lid_te, lid_ext = (
        keys("lid_train.jsonl"),
        keys("lid_val.jsonl"),
        keys("lid_test.jsonl"),
        keys("lid_external_test.jsonl"),
    )
    assert len(lid_tr & lid_va) == 0
    assert len(lid_tr & lid_te) == 0
    assert len(lid_va & lid_te) == 0
    assert len(lid_tr & lid_ext) == 0
    assert len(lid_va & lid_ext) == 0
    assert len(lid_te & lid_ext) == 0
    lid_fr = keys("lid_franco_test.jsonl")
    assert len(lid_tr & lid_fr) == 0
    assert len(lid_va & lid_fr) == 0

    sent_tr, sent_va, sent_te = keys("sent_train.jsonl"), keys("sent_val.jsonl"), keys("sent_test.jsonl")
    assert len(sent_tr & sent_va) == 0
    assert len(sent_tr & sent_te) == 0
    assert len(sent_va & sent_te) == 0


def test_jsonl_schema_and_token_tag_alignment():
    for fname in ["lid_val.jsonl", "sent_val.jsonl", "both_val.jsonl"]:
        rows = read_jsonl(PROCESSED / fname)[:50]
        assert len(rows) > 0
        for r in rows:
            for field in ["id", "text", "normalized_text", "tokens", "lid_tags", "task", "source"]:
                assert field in r
            assert len(r["tokens"]) == len(r["lid_tags"])
            assert len(r["normalized_tokens"]) == len(r["normalized_lid_tags"])
            assert set(r["lid_tags"]).issubset({"AR", "EN", "OTHER_NE"})
            if r["task"] in {"sent", "both"}:
                assert r["sentiment"] in {"Positive", "Negative", "Neutral"}


def test_base_predictor_contract():
    class DummyPredictor(BasePredictor):
        model_name = "dummy"

        def predict_tokens(self, tokens):
            return ["AR"] * len(tokens)

        def predict(self, text):
            toks = text.split()
            return PredictionResult(raw_text=text, tokens=toks, lid_tags=self.predict_tokens(toks), normalized_text=text, sentiment="Neutral")

    pred = DummyPredictor().predict("el movie كانت gamda gedan")
    assert pred.to_dict()["sentiment"] == "Neutral"
