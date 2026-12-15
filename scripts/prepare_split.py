#!/usr/bin/env python3
"""命令行脚本：按驾驶员 ID (subject) 划分 State Farm 训练集与验证集."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.split_by_driver import save_split_files


def main() -> None:
    parser = argparse.ArgumentParser(description="按驾驶员 ID 划分 State Farm 数据集")
    parser.add_argument(
        "--csv-path",
        type=str,
        default="data/state_farm/driver_imgs_list.csv",
        help="官方 driver_imgs_list.csv 路径",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/splits",
        help="输出 train.csv / val.csv / split_summary.json 的目录",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="验证集驾驶员比例（默认 0.2）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    summary = save_split_files(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        val_driver_ratio=args.val_ratio,
        seed=args.seed,
    )
    print("=" * 60)
    print("State Farm 按驾驶员 ID 分组划分完成！")
    print(f"总样本数: {summary['total_samples']} | 总驾驶员数: {summary['total_drivers']}")
    print(
        f"训练集: {summary['train_samples']} 张 ({len(summary['train_drivers'])} 名驾驶员)"
    )
    print(
        f"验证集: {summary['val_samples']} 张 ({len(summary['val_drivers'])} 名驾驶员, "
        f"占比 {summary['val_sample_ratio'] * 100:.2f}%)"
    )
    print(f"训练/验证驾驶员交集人数: {summary['driver_overlap']} (严格为 0，无数据泄漏)")
    print(f"验证集驾驶员列表: {', '.join(summary['val_drivers'])}")
    print(f"划分文件已保存至: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
