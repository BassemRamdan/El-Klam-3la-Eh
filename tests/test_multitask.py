"""Unit and contract tests for Model 3 (Joint Multitask Learning)."""

import torch
from transformers import XLMRobertaConfig

from src.inference.base import BasePredictor
from src.models.multitask import LIDHead, MultitaskModel, SentimentHead, TaskAwareBatchSampler
from src.train.train_multitask import UncertaintyWeighter, compute_weighted_loss


def _tiny_config() -> XLMRobertaConfig:
    return XLMRobertaConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
    )


def test_multitask_forward_and_gradient_isolation():
    model = MultitaskModel(pretrained=False, config_override=_tiny_config())
    input_ids = torch.randint(0, 256, (2, 10))
    attention_mask = torch.ones((2, 10), dtype=torch.long)
    lid_labels = torch.randint(0, 3, (2, 10))
    lid_labels[:, 0] = -100
    sent_labels = torch.randint(0, 3, (2,))

    out_lid = model(input_ids, attention_mask, task="lid", lid_labels=lid_labels)
    assert out_lid["lid_logits"].shape == (2, 10, 3)
    assert out_lid["sent_logits"] is None
    assert out_lid["lid_loss"] is not None

    model.zero_grad()
    out_lid["lid_loss"].backward()
    assert all(p.grad is None for p in model.sent_head.parameters())
    assert any(p.grad is not None for p in model.lid_head.parameters())

    model.zero_grad()
    out_sent = model(input_ids, attention_mask, task="sent", sentiment_labels=sent_labels)
    assert out_sent["sent_logits"].shape == (2, 3)
    assert out_sent["lid_logits"] is None
    out_sent["sent_loss"].backward()
    assert all(p.grad is None for p in model.lid_head.parameters())
    assert any(p.grad is not None for p in model.sent_head.parameters())


def test_heads_and_uncertainty_weighting():
    lid = LIDHead(hidden_size=64, num_labels=3)
    sent = SentimentHead(hidden_size=64, num_labels=3, pooling="mean")
    h = torch.randn(3, 8, 64)
    mask = torch.ones(3, 8)
    lid_y = torch.full((3, 8), -100, dtype=torch.long)
    lid_y[:, 1:4] = 0
    sent_y = torch.tensor([0, 1, 2], dtype=torch.long)

    l_out = lid(h, labels=lid_y)
    s_out = sent(h, mask, labels=sent_y)
    assert l_out["loss"].item() > 0
    assert s_out["loss"].item() > 0

    uw = UncertaintyWeighter()
    loss = compute_weighted_loss(l_out["loss"], s_out["loss"], "uncertainty", 1.0, 1.0, uw)
    assert loss.requires_grad


def test_task_aware_sampler_strategies():
    for strat in ["proportional", "temperature", "alternating", "fixed_ratio"]:
        sampler = TaskAwareBatchSampler(lid_size=20, sent_size=10, batch_size=4, strategy=strat, seed=42)
        batches = list(sampler)
        assert len(batches) > 0
        for b in batches:
            is_lid = [idx < 20 for idx in b]
            assert all(is_lid) or not any(is_lid)


def test_multitask_checkpoint_roundtrip(tmp_path):
    from src.inference.mt_predictor import MultitaskPredictor

    assert issubclass(MultitaskPredictor, BasePredictor)
    model = MultitaskModel(pretrained=False, config_override=_tiny_config())
    ckpt_dir = model.save_checkpoint(tmp_path / "mt_ckpt").parent
    loaded = MultitaskModel.load_checkpoint(ckpt_dir, device="cpu", pretrained_backbone=False)
    x = torch.randint(0, 256, (1, 6))
    m = torch.ones((1, 6), dtype=torch.long)
    model.eval()
    loaded.eval()
    with torch.no_grad():
        o1 = model(x, m, task="both")
        o2 = loaded(x, m, task="both")
    assert torch.allclose(o1["sent_logits"], o2["sent_logits"], atol=1e-5)


def test_dialect_aux_head_and_cls_mean_isolation(tmp_path):
    from src.models.multitask import prepare_sentiment_tokens

    assert prepare_sentiment_tokens(['"', "RT", "<USER>", ":", "#القدس_المحتلة", "تمام"]) == ["القدس", "المحتلة", "تمام"]
    model = MultitaskModel(
        pretrained=False,
        config_override=_tiny_config(),
        pooling="cls_mean",
        use_dialect_head=True,
        sent_class_weights=[1.3, 0.9, 0.8],
        sent_label_smoothing=0.05,
        clean_sentiment_tokens=True,
    )
    x = torch.randint(0, 256, (2, 8))
    m = torch.ones((2, 8), dtype=torch.long)
    sent_y = torch.tensor([0, 1], dtype=torch.long)
    dial_y = torch.tensor([1, 2], dtype=torch.long)

    model.zero_grad()
    out_sent = model(x, m, task="sent", sentiment_labels=sent_y, dialect_labels=dial_y)
    loss = out_sent["sent_loss"] + 0.35 * out_sent["dialect_loss"]
    loss.backward()
    assert out_sent["dialect_logits"].shape == (2, 5)
    assert all(p.grad is None for p in model.lid_head.parameters())
    assert any(p.grad is not None for p in model.dialect_head.parameters())

    ckpt_dir = model.save_checkpoint(tmp_path / "mt_aux").parent
    loaded = MultitaskModel.load_checkpoint(ckpt_dir, device="cpu", pretrained_backbone=False)
    model.eval()
    loaded.eval()
    with torch.no_grad():
        assert torch.allclose(
            model(x, m, task="sent")["sent_logits"],
            loaded(x, m, task="sent")["sent_logits"],
            atol=1e-5,
        )
