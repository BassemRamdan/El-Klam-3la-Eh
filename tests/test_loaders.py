"""Unit tests for task-aware datasets, padded DataLoaders, and tokenization."""

from pathlib import Path

from src.data.loaders import make_loader, make_multitask_loaders
from src.data.tokenizer import tag_tokens, tokenize

ROOT = Path(__file__).resolve().parents[1]
WORD_VOCAB = ROOT / "data" / "vocab" / "word_vocabulary.txt"
CHAR_VOCAB = ROOT / "data" / "vocab" / "character_vocabulary.txt"


def _loader(task: str, filename: str, text_view: str = "normalized"):
    return make_loader(
        ROOT / "data" / "processed" / filename,
        WORD_VOCAB,
        CHAR_VOCAB,
        task=task,
        text_view=text_view,
        batch_size=8,
    )


def test_tokenizer_keeps_franco_and_special_tokens_intact():
    tokens = tokenize("Check <URL> @user 3ayez 7aga 😍!")
    assert "<URL>" in tokens
    assert "3ayez" in tokens
    assert "7aga" in tokens
    tags = tag_tokens(tokens)
    assert tags[tokens.index("3ayez")] == "AR"
    assert tags[tokens.index("7aga")] == "AR"
    assert tags[tokens.index("Check")] == "EN"
    assert tags[tokens.index("<URL>")] == "OTHER_NE"


def test_lid_loader_has_lid_mask():
    batch = next(iter(_loader("lid", "lid_train.jsonl")))
    assert batch["lid_task_mask"].all()
    assert not batch["sentiment_task_mask"].any()


def test_sentiment_loader_has_sentiment_mask():
    batch = next(iter(_loader("sent", "sent_train.jsonl")))
    assert batch["sentiment_task_mask"].all()
    assert not batch["lid_task_mask"].any()


def test_multitask_loader_has_both_masks():
    batch = next(iter(_loader("both", "both_train.jsonl")))
    assert batch["lid_task_mask"].all()
    assert batch["sentiment_task_mask"].all()


def test_make_multitask_loaders_helper():
    lid_loader, sent_loader = make_multitask_loaders(
        ROOT / "data" / "processed" / "lid_train.jsonl",
        ROOT / "data" / "processed" / "sent_train.jsonl",
        WORD_VOCAB,
        CHAR_VOCAB,
        batch_size=4,
    )
    b_lid = next(iter(lid_loader))
    b_sent = next(iter(sent_loader))
    assert b_lid["lid_task_mask"].all() and not b_lid["sentiment_task_mask"].any()
    assert b_sent["sentiment_task_mask"].all() and not b_sent["lid_task_mask"].any()


def test_padding_shapes_and_attention_mask_align():
    batch = next(iter(_loader("both", "both_train.jsonl")))
    assert batch["word_ids"].shape == batch["lid_ids"].shape
    assert batch["word_ids"].shape == batch["attention_mask"].shape
    assert batch["char_ids"].shape[0] == batch["word_ids"].shape[0]
    # Ignored padding positions in lid_ids must be -100 where attention_mask is False
    pad_positions = ~batch["attention_mask"]
    if pad_positions.any():
        assert (batch["lid_ids"][pad_positions] == -100).all()


def test_raw_and_normalized_toggle_changes_text_view():
    raw_ds = _loader("both", "both_train.jsonl", text_view="raw").dataset
    norm_ds = _loader("both", "both_train.jsonl", text_view="normalized").dataset
    assert raw_ds[0]["raw_text"] == norm_ds[0]["raw_text"]
    assert raw_ds[0]["normalized_text"] == norm_ds[0]["normalized_text"]
    # Find a sample whose raw and normalized tokens differ (e.g., Franco or Arabic alef/diacritic)
    diffs = [i for i in range(len(raw_ds)) if raw_ds[i]["tokens"] != norm_ds[i]["tokens"]]
    assert len(diffs) > 0
