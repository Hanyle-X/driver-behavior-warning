#!/usr/bin/env python3
"""PyQt6 驾驶员异常行为分析与实时预警桌面系统启动入口."""

from __future__ import annotations

import argparse
import sys

from PyQt6.QtWidgets import QApplication

from src.ui.main_window import DriverWarningMainWindow


def main() -> None:
    parser = argparse.ArgumentParser(description="启动驾驶员异常行为分析与预警桌面端 (PyQt6)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="可选：启动时自动加载的 .pth 模型权重文件路径",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)
    window = DriverWarningMainWindow(default_checkpoint=args.checkpoint)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
