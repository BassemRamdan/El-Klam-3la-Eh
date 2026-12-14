"""Small reproducible hyperparameter sweep; preserves each run's checkpoint and promotes the best."""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    args = ap.parse_args()

    base = yaml.safe_load(open("configs/scratch.yaml", encoding="utf-8"))
    grid = [
        {"d_model": 64, "num_heads": 4, "num_layers": 1, "d_ff": 128, "dropout": 0.1, "learning_rate": 0.0003, "batch_size": 32},
        {"d_model": 128, "num_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "learning_rate": 0.0003, "batch_size": 32},
        {"d_model": 128, "num_heads": 8, "num_layers": 2, "d_ff": 512, "dropout": 0.2, "learning_rate": 0.0002, "batch_size": 64},
    ]

    out = Path("outputs/scratch")
    out.mkdir(parents=True, exist_ok=True)
    best_ckpt_target = Path(base["paths"]["checkpoint"])
    best_ckpt_target.parent.mkdir(parents=True, exist_ok=True)

    results = []
    best_f1 = -1.0
    best_run_ckpt = None

    for i, params in enumerate(grid, 1):
        run_ckpt = out / f"hp_run_{i}.pt"
        cfg = {
            **base,
            "model": {**base["model"], **{k: params[k] for k in ["d_model", "num_heads", "num_layers", "d_ff", "dropout"]}},
            "training": {**base["training"], "learning_rate": params["learning_rate"], "batch_size": params["batch_size"]},
            "paths": {**base["paths"], "checkpoint": str(run_ckpt)},
        }
        temp = out / f"_hp_config_{i}.yaml"
        temp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        try:
            cmd = [sys.executable, "-m", "src.train.train_scratch", "--config", str(temp), "--epochs", str(args.epochs)]
            if args.limit_train:
                cmd += ["--limit-train", str(args.limit_train)]
            if args.limit_val:
                cmd += ["--limit-val", str(args.limit_val)]
            subprocess.run(cmd, check=True)
            row = next(csv.DictReader((out / "single_run_summary.csv").open(encoding="utf-8")))
            row["run"] = i
            results.append(row)
            f1_val = float(row["best_val_macro_f1"])
            if f1_val > best_f1 and run_ckpt.exists():
                best_f1 = f1_val
                best_run_ckpt = run_ckpt
        finally:
            if temp.exists():
                temp.unlink()

    with (out / "hp_search.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    if best_run_ckpt is not None:
        shutil.copy2(best_run_ckpt, best_ckpt_target)
        print(f"Promoted best checkpoint ({best_run_ckpt.name}, val_f1={best_f1:.4f}) -> {best_ckpt_target}")
    print(f"Wrote {len(results)} runs to {out / 'hp_search.csv'}")


if __name__ == "__main__":
    main()
