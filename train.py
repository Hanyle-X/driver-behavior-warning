#!/usr/bin/env python3
"""单模型训练主入口：支持基准模型 ResNet18、主力模型 MobileNetV3 及 CBAM 改进模型."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_yaml_config
from src.data.dataset import build_dataloaders
from src.engine.trainer import train_experiment
from src.models.factory import SUPPORTED_MODELS
from src.utils.seed import select_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="驾驶员异常行为识别模型训练脚本")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="配置文件路径")
    parser.add_argument("--model", type=str, default=None, choices=SUPPORTED_MODELS, help="模型名称")
    parser.add_argument("--csv-path", type=str, default=None, help="driver_imgs_list.csv 路径")
    parser.add_argument("--train-img-dir", type=str, default=None, help="训练图像根目录 (包含 c0..c9)")
    parser.add_argument("--splits-dir", type=str, default=None, help="按人划分后的 CSV 目录")
    parser.add_argument("--output-dir", type=str, default=None, help="实验结果与权重输出根目录")
    parser.add_argument("--exp-name", type=str, default=None, help="实验子目录名（默认使用模型名）")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="批大小")
    parser.add_argument("--lr", type=float, default=None, help="初始学习率")
    parser.add_argument("--img-size", type=int, default=None, help="输入图像尺寸")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader 进程数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--device", type=str, default="auto", help="训练设备: auto / cuda / mps / cpu")
    parser.add_argument("--no-pretrained", action="store_true", help="不使用 ImageNet 预训练权重")
    parser.add_argument("--no-amp", action="store_true", help="关闭混合精度训练")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config) if Path(args.config).exists() else {}
    ds_cfg = cfg.get("dataset", {})
    tr_cfg = cfg.get("train", {})

    model_name = args.model or tr_cfg.get("model_name", "mobilenet_v3_large_cbam")
    csv_path = args.csv_path or ds_cfg.get("csv_path", "data/state_farm/driver_imgs_list.csv")
    train_img_dir = args.train_img_dir or ds_cfg.get("train_img_dir", "data/state_farm/imgs/train")
    splits_dir = args.splits_dir or ds_cfg.get("splits_dir", "data/splits")
    img_size = int(args.img_size or ds_cfg.get("img_size", 224))
    val_ratio = float(ds_cfg.get("val_driver_ratio", 0.2))
    num_workers = int(args.num_workers if args.num_workers is not None else ds_cfg.get("num_workers", 4))

    epochs = int(args.epochs or tr_cfg.get("epochs", 25))
    batch_size = int(args.batch_size or tr_cfg.get("batch_size", 64))
    lr = float(args.lr or tr_cfg.get("lr", 3e-4))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-4))
    label_smoothing = float(tr_cfg.get("label_smoothing", 0.1))
    dropout = float(tr_cfg.get("dropout", 0.3))
    warmup_epochs = int(tr_cfg.get("warmup_epochs", 2))
    seed = int(args.seed if args.seed is not None else tr_cfg.get("seed", 42))
    pretrained = (not args.no_pretrained) and bool(tr_cfg.get("pretrained", True))
    use_amp = (not args.no_amp) and bool(tr_cfg.get("amp", True))

    base_out = Path(args.output_dir or tr_cfg.get("output_dir", "outputs"))
    exp_dir = base_out / (args.exp_name or model_name)

    set_seed(seed)
    device = select_device(args.device)

    train_loader, val_loader, meta = build_dataloaders(
        train_img_dir=train_img_dir,
        splits_dir=splits_dir,
        csv_path=csv_path,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        val_driver_ratio=val_ratio,
        seed=seed,
    )
    print(
        f"数据加载完成 [{meta['mode']}]: 训练集 {meta['train_size']} 张 | 验证集 {meta['val_size']} 张"
    )

    summary = train_experiment(
        model_name=model_name,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=exp_dir,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        dropout=dropout,
        warmup_epochs=warmup_epochs,
        pretrained=pretrained,
        use_amp=use_amp,
        img_size=img_size,
    )

    print("\n" + "=" * 65)
    print(f"训练完成！模型: {summary['model_name']} (最佳轮次: Epoch {summary['best_epoch']})")
    print(
        f"Val Acc: {summary['val_acc'] * 100:.2f}% | Macro-F1: {summary['macro_f1'] * 100:.2f}% | "
        f"参数量: {summary['params_m']:.2f} M | 推理速度: {summary['fps']:.1f} FPS"
    )
    print(f"最佳权重已保存至: {summary['checkpoint']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
