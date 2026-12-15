"""PyTorch 训练主循环（支持混合精度 AMP、Cosine 预热学习率、标签平滑及论文图表自动导出）."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import CLASS_CODES, NUM_CLASSES
from src.engine.evaluator import (
    benchmark_inference,
    evaluate_model,
    get_short_class_labels,
    save_evaluation_reports,
)
from src.models.factory import count_parameters, create_model
from src.utils.plots import plot_confusion_matrix, plot_training_curves


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 2,
    min_lr_ratio: float = 0.02,
) -> LambdaLR:
    """构建带线性预热 (Warmup) 的余弦退火学习率调度器."""

    def lr_lambda(current_epoch: int) -> float:
        if warmup_epochs > 0 and current_epoch < warmup_epochs:
            return float(current_epoch + 1) / float(max(1, warmup_epochs))
        progress = (current_epoch - warmup_epochs) / float(
            max(1, total_epochs - warmup_epochs)
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:  # pragma: no cover - backward compatibility with older PyTorch 2.0
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_experiment(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    output_dir: str | Path,
    epochs: int = 25,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.1,
    dropout: float = 0.3,
    warmup_epochs: int = 2,
    pretrained: bool = True,
    use_amp: bool = True,
    img_size: int = 224,
) -> Dict[str, object]:
    """执行单个模型的完整训练、最佳权重保存、指标评估与可视化图表生成."""
    exp_dir = Path(output_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    model = create_model(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        pretrained=pretrained,
        dropout=dropout,
    ).to(device)

    param_stats = count_parameters(model)
    print(
        f"[{model_name}] 设备: {device} | 参数量: {param_stats['total_params_m']:.3f} M | "
        f"预训练: {pretrained} | Epochs: {epochs}"
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = _build_warmup_cosine_scheduler(
        optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs
    )

    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = _make_grad_scaler(enabled=amp_enabled)

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0
    best_epoch = 0
    best_ckpt_path = exp_dir / "best.pth"
    last_ckpt_path = exp_dir / "last.pth"

    for epoch in range(1, epochs + 1):
        t_start = time.time()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        pbar = tqdm(
            train_loader,
            desc=f"[{model_name}] Epoch {epoch:02d}/{epochs:02d}",
            leave=False,
        )
        for images, targets in pbar:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            autocast_dev = "cuda" if device.type == "cuda" else "cpu"
            with torch.amp.autocast(device_type=autocast_dev, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            preds = torch.argmax(logits, dim=1)
            bsz = images.size(0)
            running_loss += float(loss.item()) * bsz
            running_correct += int((preds == targets).sum().item())
            running_samples += bsz
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, running_samples)
        train_acc = running_correct / max(1, running_samples)

        val_res = evaluate_model(
            model=model,
            dataloader=val_loader,
            device=device,
            criterion=eval_criterion,
        )
        val_loss = float(val_res["loss"])
        val_acc = float(val_res["accuracy"])
        val_f1 = float(val_res["macro_f1"])
        elapsed = time.time() - t_start

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
            "time_sec": round(elapsed, 2),
        }
        history.append(row)

        ckpt_payload = {
            "model_name": model_name,
            "num_classes": NUM_CLASSES,
            "class_codes": CLASS_CODES,
            "img_size": img_size,
            "dropout": dropout,
            "epoch": epoch,
            "val_acc": val_acc,
            "best_val_acc": max(best_val_acc, val_acc),
            "state_dict": model.state_dict(),
        }
        torch.save(ckpt_payload, last_ckpt_path)

        improved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            ckpt_payload["best_val_acc"] = best_val_acc
            torch.save(ckpt_payload, best_ckpt_path)
            improved = "  <-- Best!"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc * 100:.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_acc * 100:.2f}% F1 {val_f1 * 100:.2f}% | "
            f"{elapsed:.1f}s{improved}"
        )

    # 保存训练历史日志 CSV 与曲线
    with (exp_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    plot_training_curves(history, exp_dir / "training_curves.png")

    # 加载最佳权重进行最终验证评估与推理测速
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    final_eval = evaluate_model(model, val_loader, device=device, criterion=eval_criterion)
    speed_info = benchmark_inference(model, device=device, img_size=img_size)

    cm = final_eval["confusion_matrix"]
    assert isinstance(cm, np.ndarray)
    labels = get_short_class_labels()
    plot_confusion_matrix(
        cm,
        labels,
        exp_dir / "confusion_matrix.png",
        normalize=False,
        title=f"{model_name} Confusion Matrix",
    )
    plot_confusion_matrix(
        cm,
        labels,
        exp_dir / "confusion_matrix_norm.png",
        normalize=True,
        title=f"{model_name} Normalized Confusion Matrix",
    )

    extra_meta = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "params_m": speed_info["params_m"],
        "size_mb": speed_info["size_mb"],
        "latency_ms": speed_info["latency_ms"],
        "fps": speed_info["fps"],
        "device": str(device),
    }
    save_evaluation_reports(final_eval, exp_dir, extra_meta=extra_meta)

    return {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "val_acc": final_eval["accuracy"],
        "macro_precision": final_eval["macro_precision"],
        "macro_recall": final_eval["macro_recall"],
        "macro_f1": final_eval["macro_f1"],
        "weighted_f1": final_eval["weighted_f1"],
        "params_m": speed_info["params_m"],
        "size_mb": speed_info["size_mb"],
        "latency_ms": speed_info["latency_ms"],
        "fps": speed_info["fps"],
        "checkpoint": str(best_ckpt_path),
    }
