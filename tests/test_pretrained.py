"""Unit tests for Model 2 (Separate XLM-R LID & Sentiment) components."""

import torch
from transformers import XLMRobertaConfig

from src.inference.base import BasePredictor
from src.inference.hf_predictor import HFPredictor
from src.models.pretrained import HFSentimentClassifier, HFTokenTagger, align_word_labels_to_subwords


def _tiny_cfg() -> XLMRobertaConfig:
    return XLMRobertaConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
    )


def test_word_ids_alignment_and_masking():
    word_ids = [None, 0, 0, 1, 2, 2, 2, None]
    labels = [0, 1, 2]
    aligned = align_word_labels_to_subwords(word_ids, labels)
    assert aligned == [-100, 0, -100, 1, 2, -100, -100, -100]


def test_separate_hf_models_forward_and_checkpoint(tmp_path):
    assert issubclass(HFPredictor, BasePredictor)
    lid = HFTokenTagger(pretrained=False, config_override=_tiny_cfg())
    sent = HFSentimentClassifier(pretrained=False, config_override=_tiny_cfg())

    x = torch.randint(0, 256, (2, 8))
    mask = torch.ones((2, 8), dtype=torch.long)
    lid_y = torch.full((2, 8), -100, dtype=torch.long)
    lid_y[:, 1:4] = 1
    sent_y = torch.tensor([0, 2], dtype=torch.long)

    l_out = lid(x, mask, labels=lid_y)
    s_out = sent(x, mask, labels=sent_y)
    assert l_out["logits"].shape == (2, 8, 3)
    assert s_out["logits"].shape == (2, 3)
    assert l_out["loss"].item() > 0
    assert s_out["loss"].item() > 0

    lid_dir = lid.save_checkpoint(tmp_path / "hf_lid").parent
    sent_dir = sent.save_checkpoint(tmp_path / "hf_sent").parent
    assert HFTokenTagger.load_checkpoint(lid_dir, device="cpu")(x, mask)["logits"].shape == (2, 8, 3)
    assert HFSentimentClassifier.load_checkpoint(sent_dir, device="cpu")(x, mask)["logits"].shape == (2, 3)
