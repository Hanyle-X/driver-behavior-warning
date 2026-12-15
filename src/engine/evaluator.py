"""模型验证评估、分类指标计算与推理速度基准测试."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import CLASS_CODES, NUM_CLASSES, STATE_FARM_CLASSES
from src.models.factory import count_parameters


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    num_classes: int = NUM_CLASSES,
) -> Dict[str, object]:
    """在验证集/测试集上计算 Loss、Accuracy、Precision、Recall、F1 及混淆矩阵."""
    model.eval()
    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = loss_fn(logits, targets)
        preds = torch.argmax(logits, dim=1)

        batch_sz = images.size(0)
        total_loss += float(loss.item()) * batch_sz
        total_samples += batch_sz

        t_np = targets.cpu().numpy()
        p_np = preds.cpu().numpy()
        np.add.at(cm, (t_np, p_np), 1)

    avg_loss = total_loss / max(1, total_samples)
    correct = int(np.trace(cm))
    accuracy = correct / max(1, total_samples)

    per_class: List[Dict[str, object]] = []
    precisions, recalls, f1s, supports = [], [], [], []

    for idx in range(num_classes):
        tp = float(cm[idx, idx])
        fp = float(cm[:, idx].sum() - tp)
        fn = float(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        info = STATE_FARM_CLASSES[idx] if idx < len(STATE_FARM_CLASSES) else None
        per_class.append(
            {
                "index": idx,
                "code": info.code if info else f"c{idx}",
                "name_en": info.name_en if info else f"Class {idx}",
                "name_zh": info.name_zh if info else f"类别{idx}",
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": support,
            }
        )
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

    total_sup = max(1, sum(supports))
    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_sup)

    return {
        "loss": round(avg_loss, 5),
        "accuracy": round(float(accuracy), 5),
        "macro_precision": round(macro_precision, 5),
        "macro_recall": round(macro_recall, 5),
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "total_samples": total_samples,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    img_size: int = 224,
    warmup_runs: int = 15,
    timed_runs: int = 60,
) -> Dict[str, float]:
    """测量单帧前向推理平均耗时 (ms)、吞吐帧率 (FPS) 与模型参数量 (M)."""
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)

    for _ in range(warmup_runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(timed_runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / max(1, timed_runs)) * 1000.0
    fps = 1000.0 / max(1e-6, latency_ms)
    param_info = count_parameters(model)
    param_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)

    return {
        "latency_ms": round(latency_ms, 3),
        "fps": round(fps, 2),
        "params_m": param_info["total_params_m"],
        "size_mb": round(param_size_mb, 2),
    }


def save_evaluation_reports(
    eval_result: Dict[str, object],
    output_dir: str | Path,
    extra_meta: Optional[Dict[str, object]] = None,
) -> None:
    """将分类报告与核心指标导出为 CSV 和 JSON 文件，方便毕业论文制表."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    per_class = eval_result["per_class"]
    assert isinstance(per_class, list)
    csv_path = out / "classification_report.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["code", "name_zh", "name_en", "precision", "recall", "f1", "support"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_class:
            writer.writerow({k: row[k] for k in fieldnames})

    summary = {
        "loss": eval_result["loss"],
        "accuracy": eval_result["accuracy"],
        "macro_precision": eval_result["macro_precision"],
        "macro_recall": eval_result["macro_recall"],
        "macro_f1": eval_result["macro_f1"],
        "weighted_f1": eval_result["weighted_f1"],
        "total_samples": eval_result["total_samples"],
    }
    if extra_meta:
        summary.update(extra_meta)

    with (out / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def get_short_class_labels() -> List[str]:
    """生成用于混淆矩阵坐标轴的简短标签（如 c0:Safe, c1:Text-R）."""
    short_names = [
        "c0:Safe",
        "c1:Text-R",
        "c2:Phone-R",
        "c3:Text-L",
        "c4:Phone-L",
        "c5:Radio",
        "c6:Drink",
        "c7:ReachBack",
        "c8:Makeup",
        "c9:TalkPass",
    ]
    return short_names if len(short_names) == len(CLASS_CODES) else list(CLASS_CODES)
