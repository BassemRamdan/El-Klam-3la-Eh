"""Unit tests for M5 WordCharCNN, metrics, switch-point analysis, and dialect breakdown."""

import torch

from src.evaluation.metrics import (
    compute_classification_summary,
    compute_dialect_breakdown,
    compute_script_breakdown,
    compute_switch_point_breakdown,
)
from src.features.char_features import WordCharCNN, encode_batch_word_chars
from src.models.scratch import ScratchTransformerTagger


def test_word_char_cnn_hook_shape():
    char_vocab = {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3, "c": 4}
    tokens = [["abc", "ba"], ["c", "abc", "aa"]]
    char_tensor = encode_batch_word_chars(tokens, char_vocab, max_seq_len=3, max_word_len=6)
    assert char_tensor.shape == (2, 3, 6)

    cnn = WordCharCNN(char_vocab_size=len(char_vocab), out_dim=32)
    extra = cnn(char_tensor)
    assert extra.shape == (2, 3, 32)

    tagger = ScratchTransformerTagger(vocab_size=10, d_model=32, num_heads=4, num_layers=1, d_ff=64, max_len=16)
    word_ids = torch.tensor([[2, 3, 0], [4, 5, 6]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    logits = tagger(word_ids, mask, extra_token_features=extra)
    assert logits.shape == (2, 3, 3)


def test_switch_script_and_dialect_breakdowns():
    lid_records = [
        {
            "raw_text": "el movie كانت gamda",
            "gold_lid_tags": ["AR", "EN", "AR", "AR"],
            "predicted_lid_tags": ["AR", "EN", "AR", "EN"],
        },
        {
            "raw_text": "الحمد لله تمام",
            "gold_lid_tags": ["AR", "AR", "AR"],
            "predicted_lid_tags": ["AR", "AR", "AR"],
        },
    ]
    sw = compute_switch_point_breakdown(lid_records)
    assert sw["Switch-Boundary Tokens"]["tokens"] == 3
    assert sw["Monolingual Sentences"]["accuracy"] == 1.0

    sc = compute_script_breakdown(lid_records)
    assert sc["Arabic Script Only"]["tokens"] == 3
    assert sc["Mixed AR+EN"]["tokens"] == 4

    sent_records = [
        {"gold_sentiment": "Positive", "predicted_sentiment": "Positive", "dialect": "egypt"},
        {"gold_sentiment": "Negative", "predicted_sentiment": "Neutral", "dialect": "gulf"},
    ]
    dial = compute_dialect_breakdown(sent_records)
    assert dial["egypt"]["accuracy"] == 1.0
    assert dial["gulf"]["accuracy"] == 0.0

    summary = compute_classification_summary(["Positive", "Negative"], ["Positive", "Neutral"], ["Positive", "Negative", "Neutral"])
    assert summary["accuracy"] == 0.5
