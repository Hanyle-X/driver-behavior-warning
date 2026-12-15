#!/usr/bin/env python3
"""将训练好的 PyTorch .pth 权重导出为 ONNX 格式，便于跨平台轻量化部署."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.models.factory import load_model_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="导出驾驶员行为识别模型为 ONNX")
    parser.add_argument("--checkpoint", type=str, required=True, help="输入 .pth 权重路径")
    parser.add_argument("--output", type=str, default=None, help="输出 .onnx 路径")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 版本")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    onnx_path = Path(args.output) if args.output else ckpt_path.with_suffix(".onnx")

    model, meta = load_model_from_checkpoint(ckpt_path, device="cpu")
    img_size = int(meta.get("img_size", 224))
    dummy = torch.randn(1, 3, img_size, img_size)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    print(f"ONNX 导出成功: {onnx_path} (模型: {meta['model_name']}, 输入尺寸: {img_size}x{img_size})")


if __name__ == "__main__":
    main()
