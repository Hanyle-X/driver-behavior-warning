#!/usr/bin/env python3
"""模型独立评估、推理测速与 Grad-CAM 可解释性可视化导出脚本."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.config import INDEX_TO_INFO
from src.data.dataset import StateFarmSplitDataset, build_transforms
from src.engine.evaluator import (
    benchmark_inference,
    evaluate_model,
    get_short_class_labels,
    save_evaluation_reports,
)
from src.models.factory import get_gradcam_target_layer, load_model_from_checkpoint
from src.utils.gradcam import GradCAM
from src.utils.plots import plot_confusion_matrix
from src.utils.seed import select_device
from torch.utils.data import DataLoader


def export_gradcam_samples(
    model,
    dataset: StateFarmSplitDataset,
    device,
    img_size: int,
    output_dir: Path,
    num_samples: int = 10,
) -> None:
    """从验证集中均匀抽取样本生成原图 + Grad-CAM 热力图拼接图."""
    cam_dir = output_dir / "gradcam_samples"
    cam_dir.mkdir(parents=True, exist_ok=True)

    target_layer = get_gradcam_target_layer(model)
    cam_extractor = GradCAM(model, target_layer)
    tf = build_transforms(img_size=img_size, is_train=False)

    step = max(1, len(dataset) // max(1, num_samples))
    indices = list(range(0, len(dataset), step))[:num_samples]

    try:
        for idx_num, sample_idx in enumerate(indices):
            img_path, true_label, _ = dataset.samples[sample_idx]
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            tensor = tf(rgb_pil).unsqueeze(0).to(device)

            cam_map, pred_idx, probs = cam_extractor.generate(tensor)
            overlay = GradCAM.overlay_on_bgr(bgr, cam_map, alpha=0.45)

            true_info = INDEX_TO_INFO[true_label]
            pred_info = INDEX_TO_INFO[pred_idx]
            conf = float(probs[pred_idx]) * 100.0

            banner = f"True: {true_info.code} ({true_info.name_en}) | Pred: {pred_info.code} ({conf:.1f}%)"
            side_by_side = np.hstack([bgr, overlay])
            color = (40, 180, 40) if pred_idx == true_label else (40, 40, 220)
            cv2.rectangle(side_by_side, (0, 0), (side_by_side.shape[1], 36), (20, 20, 20), -1)
            cv2.putText(
                side_by_side,
                banner,
                (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(cam_dir / f"sample_{idx_num:02d}_{true_info.code}.jpg"), side_by_side)
    finally:
        cam_extractor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="评估训练好的权重并生成混淆矩阵与 Grad-CAM")
    parser.add_argument("--checkpoint", type=str, required=True, help=".pth 权重路径")
    parser.add_argument("--val-csv", type=str, default="data/splits/val.csv", help="验证集 CSV")
    parser.add_argument(
        "--train-img-dir",
        type=str,
        default="data/state_farm/imgs/train",
        help="图像根目录",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="评估输出目录")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--gradcam-samples", type=int, default=10, help="导出 Grad-CAM 样例数量")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    model, meta = load_model_from_checkpoint(args.checkpoint, device=device)
    img_size = int(meta.get("img_size", 224))
    model_name = str(meta.get("model_name", "model"))

    out_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    val_ds = StateFarmSplitDataset(
        split_csv=args.val_csv,
        img_root=args.train_img_dir,
        transform=build_transforms(img_size=img_size, is_train=False),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    eval_res = evaluate_model(model, val_loader, device=device)
    speed_res = benchmark_inference(model, device=device, img_size=img_size)
    save_evaluation_reports(eval_res, out_dir, extra_meta={**meta, **speed_res})

    cm = eval_res["confusion_matrix"]
    labels = get_short_class_labels()
    plot_confusion_matrix(
        cm,
        labels,
        out_dir / "confusion_matrix.png",
        normalize=False,
        title=f"{model_name} Confusion Matrix",
    )
    plot_confusion_matrix(
        cm,
        labels,
        out_dir / "confusion_matrix_norm.png",
        normalize=True,
        title=f"{model_name} Normalized Confusion Matrix",
    )

    if args.gradcam_samples > 0:
        export_gradcam_samples(
            model=model,
            dataset=val_ds,
            device=device,
            img_size=img_size,
            output_dir=out_dir,
            num_samples=args.gradcam_samples,
        )

    print("=" * 60)
    print(f"评估模型: {model_name} | 样本数: {eval_res['total_samples']}")
    print(
        f"Accuracy: {eval_res['accuracy'] * 100:.2f}% | "
        f"Macro-P: {eval_res['macro_precision'] * 100:.2f}% | "
        f"Macro-R: {eval_res['macro_recall'] * 100:.2f}% | "
        f"Macro-F1: {eval_res['macro_f1'] * 100:.2f}%"
    )
    print(
        f"参数量: {speed_res['params_m']:.2f} M | 单帧延迟: {speed_res['latency_ms']:.2f} ms | "
        f"推理帧率: {speed_res['fps']:.1f} FPS"
    )
    print(f"评估报告与图表已保存至: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
