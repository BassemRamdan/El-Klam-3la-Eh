"""Confusion matrix visualization helper for M5 evaluation."""

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_confusion_matrix_png(
    cm: Sequence[Sequence[int]],
    labels: Sequence[str],
    title: str,
    output_path: Path,
    cmap: str = "Blues",
) -> None:
    """Render and save a normalized + count annotated confusion matrix PNG."""
    arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(1.0, arr.sum(axis=1, keepdims=True))
    norm = arr / row_sums

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(norm, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title, fontsize=10.5, fontweight="bold")

    for i in range(len(labels)):
        for j in range(len(labels)):
            cnt = int(arr[i, j])
            pct = norm[i, j] * 100.0
            color = "white" if norm[i, j] > 0.55 else "#0f172a"
            ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=8.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
