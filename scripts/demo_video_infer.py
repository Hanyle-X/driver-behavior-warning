#!/usr/bin/env python3
"""命令行离线视频流滑动窗口预警推理脚本（输出带预警状态叠加的结果视频）."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from PIL import Image
import torch

from src.config import INDEX_TO_INFO
from src.data.dataset import build_transforms
from src.models.factory import load_model_from_checkpoint
from src.utils.seed import select_device
from src.warning.sliding_window import SlidingWindowConfig, SlidingWindowWarningEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="视频文件滑动窗口多帧预警离线处理")
    parser.add_argument("--checkpoint", type=str, required=True, help=".pth 权重路径")
    parser.add_argument("--source", type=str, required=True, help="输入视频文件路径")
    parser.add_argument("--output", type=str, default="outputs/demo_warning_out.mp4", help="输出视频路径")
    parser.add_argument("--window-size", type=int, default=15, help="滑动窗口长度")
    parser.add_argument("--trigger-ratio", type=float, default=0.65, help="异常帧占比阈值")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    model, meta = load_model_from_checkpoint(args.checkpoint, device=device)
    img_size = int(meta.get("img_size", 224))
    tf = build_transforms(img_size=img_size, is_train=False)

    engine = SlidingWindowWarningEngine(
        SlidingWindowConfig(window_size=args.window_size, trigger_ratio=args.trigger_ratio)
    )

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开输入视频: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_in,
        (w, h),
    )

    frame_idx = 0
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensor = tf(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()

        decision = engine.update(probs, timestamp=frame_idx / fps_in)
        proc_fps = 1.0 / max(1e-4, time.perf_counter() - t0)

        win_info = INDEX_TO_INFO[decision.window_pred_idx]
        raw_info = INDEX_TO_INFO[decision.raw_pred_idx]
        color = (0, 0, 235) if decision.is_warning else (40, 190, 40)

        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 4)
        cv2.rectangle(frame, (0, 0), (w, 42), (18, 22, 32), -1)
        status = (
            f"WARNING L{decision.risk_level}: {win_info.code} {win_info.name_en} "
            f"({decision.abnormal_prob * 100:.1f}%)"
            if decision.is_warning
            else f"SAFE DRIVING ({decision.window_confidence * 100:.1f}%)"
        )
        cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
        sub = (
            f"Raw: {raw_info.code} ({decision.raw_confidence * 100:.0f}%) | "
            f"WinRatio: {decision.abnormal_ratio * 100:.0f}% | {proc_fps:.1f} FPS"
        )
        cv2.putText(
            frame, sub, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 2, cv2.LINE_AA
        )
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"处理完成！共处理 {frame_idx} 帧，检测到 {len(engine.events)} 次预警事件 -> {out_path}")


if __name__ == "__main__":
    main()
