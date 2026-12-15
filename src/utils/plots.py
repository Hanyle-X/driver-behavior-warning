"""论文实验图表绘制模块：训练收敛曲线、混淆矩阵及消融对比柱状图."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(history: Sequence[Dict[str, float]], save_path: str | Path) -> None:
    """绘制训练集与验证集 Loss / Accuracy 收敛曲线."""
    if not history:
        return
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    train_acc = [float(row["train_acc"]) * 100.0 for row in history]
    val_acc = [float(row["val_acc"]) * 100.0 for row in history]

    best_idx = int(np.argmax(val_acc))
    best_epoch = epochs[best_idx]
    best_acc = val_acc[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

    axes[0].plot(epochs, train_loss, label="Train Loss", linewidth=2.0, color="#2563eb")
    axes[0].plot(epochs, val_loss, label="Val Loss", linewidth=2.0, color="#dc2626")
    axes[0].set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="Train Acc (%)", linewidth=2.0, color="#2563eb")
    axes[1].plot(epochs, val_acc, label="Val Acc (%)", linewidth=2.0, color="#16a34a")
    axes[1].scatter([best_epoch], [best_acc], color="#dc2626", zorder=5)
    axes[1].annotate(
        f"Best: {best_acc:.2f}% (Ep {best_epoch})",
        xy=(best_epoch, best_acc),
        xytext=(max(1, best_epoch - len(epochs) * 0.25), max(10.0, best_acc - 8.0)),
        arrowprops={"arrowstyle": "->", "color": "#dc2626"},
        fontsize=9,
        fontweight="bold",
    )
    axes[1].set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_labels: Sequence[str],
    save_path: str | Path,
    normalize: bool = False,
    title: str = "Confusion Matrix",
) -> None:
    """绘制 10 类驾驶员行为混淆矩阵."""
    matrix = cm.astype(np.float64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(8.8, 7.5), dpi=200)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(class_labels, fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")

    thresh = matrix.max() / 2.0 if matrix.size > 0 else 0.5
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text = f"{matrix[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if matrix[i, j] > thresh else "#1e293b",
            )

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(
    rows: List[Dict[str, object]],
    save_path: str | Path,
) -> None:
    """绘制多模型准确率/F1 与轻量化指标（参数量/FPS）对比图."""
    if not rows:
        return
    names = [str(r["model_name"]) for r in rows]
    accs = [float(r["val_acc"]) * 100.0 for r in rows]
    f1s = [float(r["macro_f1"]) * 100.0 for r in rows]
    params = [float(r["params_m"]) for r in rows]
    fps_vals = [float(r["fps"]) for r in rows]

    x = np.arange(len(names))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    b1 = axes[0].bar(x - width / 2, accs, width, label="Val Acc (%)", color="#2563eb")
    b2 = axes[0].bar(x + width / 2, f1s, width, label="Macro-F1 (%)", color="#10b981")
    axes[0].set_title("Classification Performance Comparison", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=9)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_ylim(max(0.0, min(accs + f1s) - 10.0), 103.0)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.4,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2 = axes[1]
    ax2_r = ax2.twinx()
    p_bars = ax2.bar(x - width / 2, params, width, label="Params (M)", color="#f59e0b")
    f_bars = ax2_r.bar(x + width / 2, fps_vals, width, label="Inference FPS", color="#6366f1")
    ax2.set_title("Model Complexity & Inference Speed", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=22, ha="right", fontsize=9)
    ax2.set_ylabel("Parameters (M)", color="#b45309")
    ax2_r.set_ylabel("Throughput (FPS)", color="#4338ca")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="upper right")
    for bar in p_bars:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.1,
            f"{h:.2f}M",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for bar in f_bars:
        h = bar.get_height()
        ax2_r.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.0,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
