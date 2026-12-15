#!/usr/bin/env python3
"""
自动化对比实验与消融实验一键运行脚本.

默认依次在同一驾驶员划分数据集与相同超参数下训练并评估：
1. resnet18                 (基准模型 Baseline)
2. mobilenet_v3_large       (轻量化主力模型 Backbone)
3. mobilenet_v3_large_ca    (消融实验：+通道注意力 Channel Attention)
4. mobilenet_v3_large_sa    (消融实验：+空间注意力 Spatial Attention)
5. mobilenet_v3_large_cbam  (本文完整方法：+CBAM 双重注意力机制)

运行结束后自动汇总生成：
- outputs/ablation_summary.csv
- outputs/ablation_summary.md (可直接复制到论文实验章节的 Markdown 表格)
- outputs/ablation_comparison.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from src.config import load_yaml_config
from src.data.dataset import build_dataloaders
from src.engine.trainer import train_experiment
from src.utils.plots import plot_ablation_comparison
from src.utils.seed import select_device, set_seed

DEFAULT_ABLATION_MODELS = [
    "resnet18",
    "mobilenet_v3_large",
    "mobilenet_v3_large_ca",
    "mobilenet_v3_large_sa",
    "mobilenet_v3_large_cbam",
]


def write_markdown_table(rows: List[Dict[str, object]], md_path: Path) -> None:
    """导出毕业论文可直接引用的实验对比 Markdown 表格."""
    lines = [
        "# 基准模型对比与 CBAM 消融实验汇总表",
        "",
        "| 模型架构 | Val Acc (%) | Macro-P (%) | Macro-R (%) | Macro-F1 (%) | 参数量 (M) | 权重体积 (MB) | 单帧延迟 (ms) | 推理速度 (FPS) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model_name']}` | {float(r['val_acc']) * 100:.2f} | "
            f"{float(r['macro_precision']) * 100:.2f} | {float(r['macro_recall']) * 100:.2f} | "
            f"{float(r['macro_f1']) * 100:.2f} | {float(r['params_m']):.2f} | "
            f"{float(r['size_mb']):.2f} | {float(r['latency_ms']):.2f} | {float(r['fps']):.1f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="运行基准对比实验与 CBAM 消融实验")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_ABLATION_MODELS,
        help="待对比的模型列表",
    )
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--train-img-dir", type=str, default=None)
    parser.add_argument("--splits-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config) if Path(args.config).exists() else {}
    ds_cfg = cfg.get("dataset", {})
    tr_cfg = cfg.get("train", {})

    csv_path = args.csv_path or ds_cfg.get("csv_path", "data/state_farm/driver_imgs_list.csv")
    train_img_dir = args.train_img_dir or ds_cfg.get("train_img_dir", "data/state_farm/imgs/train")
    splits_dir = args.splits_dir or ds_cfg.get("splits_dir", "data/splits")
    img_size = int(ds_cfg.get("img_size", 224))
    val_ratio = float(ds_cfg.get("val_driver_ratio", 0.2))
    num_workers = int(args.num_workers if args.num_workers is not None else ds_cfg.get("num_workers", 4))

    epochs = int(args.epochs or tr_cfg.get("epochs", 25))
    batch_size = int(args.batch_size or tr_cfg.get("batch_size", 64))
    lr = float(args.lr or tr_cfg.get("lr", 3e-4))
    out_root = Path(args.output_dir or tr_cfg.get("output_dir", "outputs"))
    out_root.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    set_seed(args.seed)

    train_loader, val_loader, meta = build_dataloaders(
        train_img_dir=train_img_dir,
        splits_dir=splits_dir,
        csv_path=csv_path,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        val_driver_ratio=val_ratio,
        seed=args.seed,
    )
    print(
        f"统一实验数据集已就绪: 训练集 {meta['train_size']} 张 | 验证集 {meta['val_size']} 张"
    )

    summary_rows: List[Dict[str, object]] = []
    for idx, model_name in enumerate(args.models, start=1):
        print("\n" + "#" * 70)
        print(f"[{idx}/{len(args.models)}] 开始训练实验组: {model_name}")
        print("#" * 70)
        set_seed(args.seed)
        res = train_experiment(
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            output_dir=out_root / model_name,
            epochs=epochs,
            lr=lr,
            weight_decay=float(tr_cfg.get("weight_decay", 1e-4)),
            label_smoothing=float(tr_cfg.get("label_smoothing", 0.1)),
            dropout=float(tr_cfg.get("dropout", 0.3)),
            warmup_epochs=int(tr_cfg.get("warmup_epochs", 2)),
            pretrained=bool(tr_cfg.get("pretrained", True)),
            use_amp=bool(tr_cfg.get("amp", True)),
            img_size=img_size,
        )
        summary_rows.append(res)

    csv_file = out_root / "ablation_summary.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    md_file = out_root / "ablation_summary.md"
    write_markdown_table(summary_rows, md_file)
    plot_ablation_comparison(summary_rows, out_root / "ablation_comparison.png")

    print("\n" + "=" * 70)
    print("全部对比与消融实验已完成！汇总文件：")
    print(f"- CSV 表格: {csv_file}")
    print(f"- Markdown 论文表格: {md_file}")
    print(f"- 可视化对比图: {out_root / 'ablation_comparison.png'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
