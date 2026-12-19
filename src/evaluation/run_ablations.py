"""M5 Controlled Ablations: 2x2 Grid (Norm x WordCharCNN), OTHER_NE Class Weights, and 3-Seed Stability."""

import csv
import random
import statistics
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

from src.data.loaders import load_vocab, make_loader
from src.features.char_features import WordCharCNN, encode_batch_word_chars
from src.models.scratch import ScratchTransformerTagger


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_eval_ablation(
    text_view: str = "normalized",
    use_char_cnn: bool = False,
    class_weights: Optional[List[float]] = None,
    seed: int = 42,
    epochs: int = 6,
) -> dict:
    _seed(seed)
    cfg = yaml.safe_load(Path("configs/scratch.yaml").read_text(encoding="utf-8"))
    mc, tr, paths = cfg["model"], cfg["training"], cfg["paths"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    word_vocab = load_vocab(paths["word_vocab"])
    char_vocab = load_vocab(paths["character_vocab"])
    bs = int(tr["batch_size"])

    train_loader = make_loader(paths["train"], paths["word_vocab"], paths["character_vocab"], task="lid", text_view=text_view, batch_size=bs, shuffle=True)
    val_loader = make_loader(paths["val"], paths["word_vocab"], paths["character_vocab"], task="lid", text_view=text_view, batch_size=128)
    test_loader = make_loader(paths["test"], paths["word_vocab"], paths["character_vocab"], task="lid", text_view=text_view, batch_size=128)
    franco_loader = make_loader("data/processed/lid_franco_test.jsonl", paths["word_vocab"], paths["character_vocab"], task="lid", text_view=text_view, batch_size=128)

    model = ScratchTransformerTagger(
        len(word_vocab),
        d_model=mc["d_model"],
        num_heads=mc["num_heads"],
        num_layers=mc["num_layers"],
        d_ff=mc["d_ff"],
        dropout=mc["dropout"],
        max_len=mc["max_len"],
    ).to(device)
    char_cnn = WordCharCNN(len(char_vocab), out_dim=mc["d_model"]).to(device) if use_char_cnn else None

    params = list(model.parameters()) + (list(char_cnn.parameters()) if char_cnn is not None else [])
    opt = torch.optim.AdamW(params, lr=float(tr["learning_rate"]), weight_decay=float(tr["weight_decay"]))
    cw = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=cw, ignore_index=-100)

    total_steps = max(1, len(train_loader) * epochs)
    warmup = max(1, int(total_steps * 0.1))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup)))
    )

    def _eval(loader):
        model.eval()
        if char_cnn is not None:
            char_cnn.eval()
        ys, ps = [], []
        with torch.no_grad():
            for b in loader:
                ids = b["word_ids"].to(device)
                mask = b["attention_mask"].to(device)
                labels = b["lid_ids"].to(device)
                extra = char_cnn(encode_batch_word_chars(b["tokens"], char_vocab, ids.size(1), device=device)) if char_cnn is not None else None
                logits = model(ids, mask, extra_token_features=extra)
                pred = logits.argmax(-1)
                valid = labels.ne(-100)
                ys.extend(labels[valid].cpu().tolist())
                ps.extend(pred[valid].cpu().tolist())
        macro = float(f1_score(ys, ps, average="macro", labels=[0, 1, 2], zero_division=0))
        per_cls = f1_score(ys, ps, average=None, labels=[0, 1, 2], zero_division=0)
        return macro, float(per_cls[2])

    best_val, best_state, best_cnn_state = -1.0, None, None
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        if char_cnn is not None:
            char_cnn.train()
        for b in train_loader:
            ids = b["word_ids"].to(device)
            mask = b["attention_mask"].to(device)
            labels = b["lid_ids"].to(device)
            opt.zero_grad(set_to_none=True)
            extra = char_cnn(encode_batch_word_chars(b["tokens"], char_vocab, ids.size(1), device=device)) if char_cnn is not None else None
            loss = loss_fn(model(ids, mask, extra_token_features=extra).reshape(-1, 3), labels.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        val_f1, _ = _eval(val_loader)
        if val_f1 > best_val:
            best_val = val_f1
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if char_cnn is not None:
                best_cnn_state = {k: v.detach().cpu() for k, v in char_cnn.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if char_cnn is not None and best_cnn_state is not None:
        char_cnn.load_state_dict({k: v.to(device) for k, v in best_cnn_state.items()})

    test_f1, test_other_f1 = _eval(test_loader)
    franco_f1, _ = _eval(franco_loader)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "val_macro_f1": round(best_val, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_other_ne_f1": round(test_other_f1, 4),
        "franco_macro_f1": round(franco_f1, 4),
        "time_sec": elapsed,
    }


def main() -> None:
    out_dir = Path("outputs/ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    grid = [
        ("Raw Baseline (Norm=OFF, CharCNN=OFF)", "raw", False, None),
        ("Normalized Only (Norm=ON, CharCNN=OFF)", "normalized", False, None),
        ("Raw + WordCharCNN (Norm=OFF, CharCNN=ON)", "raw", True, None),
        ("Full Features (Norm=ON, CharCNN=ON)", "normalized", True, None),
        ("OTHER_NE Weighted [1,1,2.5] (Norm=ON, CharCNN=ON)", "normalized", True, [1.0, 1.0, 2.5]),
    ]

    for name, view, cnn, cw in grid:
        res = _train_eval_ablation(text_view=view, use_char_cnn=cnn, class_weights=cw, seed=42, epochs=6)
        row = {
            "experiment": name,
            "normalization": view == "normalized",
            "char_cnn": cnn,
            "class_weights": str(cw or "uniform"),
            "seed": "42",
            **res,
        }
        rows.append(row)
        print(f"[ABLATION] {name}: test_f1={res['test_macro_f1']} franco_f1={res['franco_macro_f1']} other_ne_f1={res['test_other_ne_f1']}", flush=True)

    # 3-seed stability check on Normalized Model 1
    seed_results = [_train_eval_ablation(text_view="normalized", use_char_cnn=False, seed=s, epochs=6) for s in (42, 123, 777)]
    t_f1s = [r["test_macro_f1"] for r in seed_results]
    fr_f1s = [r["franco_macro_f1"] for r in seed_results]
    rows.append({
        "experiment": "3-Seed Mean ± Std (Norm=ON, CharCNN=OFF)",
        "normalization": True,
        "char_cnn": False,
        "class_weights": "uniform",
        "seed": "42,123,777",
        "val_macro_f1": round(statistics.mean(r["val_macro_f1"] for r in seed_results), 4),
        "test_macro_f1": f"{statistics.mean(t_f1s):.4f} ± {statistics.stdev(t_f1s):.4f}",
        "test_other_ne_f1": round(statistics.mean(r["test_other_ne_f1"] for r in seed_results), 4),
        "franco_macro_f1": f"{statistics.mean(fr_f1s):.4f} ± {statistics.stdev(fr_f1s):.4f}",
        "time_sec": round(sum(r["time_sec"] for r in seed_results), 2),
    })

    with (out_dir / "ablation_table.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[ABLATION] Saved {out_dir / 'ablation_table.csv'}")


if __name__ == "__main__":
    main()
