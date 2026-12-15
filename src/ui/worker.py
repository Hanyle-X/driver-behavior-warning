"""后台视频采集与深度学习推理线程 (QThread)，保证 PyQt6 主界面高帧率不卡顿."""

from __future__ import annotations

import time
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image
from PyQt6.QtCore import QRectF, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen
import torch
import torch.nn as nn

from src.data.dataset import build_transforms
from src.models.factory import get_gradcam_target_layer
from src.utils.gradcam import GradCAM
from src.warning.sliding_window import SlidingWindowDecision, SlidingWindowWarningEngine


def render_hud_on_qimage(
    qimg: QImage,
    decision: SlidingWindowDecision,
    fps: float,
    is_demo_untrained: bool = False,
) -> QImage:
    """使用 Qt 原生 QPainter 在视频帧上绘制抗锯齿中文 HUD 状态叠层（跨平台绝无中文乱码）."""
    canvas = qimg.convertToFormat(QImage.Format.Format_RGB888).copy()
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    w = canvas.width()
    h = canvas.height()

    if decision.is_warning:
        if decision.risk_level >= 3:
            accent = QColor(239, 68, 68)
        elif decision.risk_level == 2:
            accent = QColor(249, 115, 22)
        else:
            accent = QColor(234, 179, 8)
    else:
        accent = QColor(34, 197, 94)

    # 绘制四周边框状态指示
    pen = QPen(accent)
    pen.setWidth(max(3, int(min(w, h) * 0.008)))
    painter.setPen(pen)
    painter.drawRect(2, 2, w - 4, h - 4)

    # 顶部半透明 HUD 信息栏
    bar_h = max(44, int(h * 0.09))
    painter.fillRect(0, 0, w, bar_h, QColor(15, 23, 42, 195))

    font_main = QFont()
    font_main.setPointSize(max(11, int(bar_h * 0.30)))
    font_main.setBold(True)
    painter.setFont(font_main)
    painter.setPen(accent)

    if decision.is_warning:
        title_text = (
            f"⚠ {decision.risk_label}：{decision.window_pred_zh} ({decision.window_pred_code}) "
            f"| 异常概率 {decision.abnormal_prob * 100:.1f}% | 持续 {decision.active_duration_sec:.1f}s"
        )
    else:
        fill_cur, fill_max = decision.window_fill
        title_text = (
            f"✓ 正常驾驶监测中 | 安全置信度 {decision.window_confidence * 100:.1f}% "
            f"| 窗口缓存 [{fill_cur}/{fill_max}]"
        )
    painter.drawText(
        QRectF(14, 0, w - 140, bar_h),
        int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
        title_text,
    )

    # 右上角 FPS 标签
    painter.setPen(QColor(226, 232, 240))
    painter.drawText(
        QRectF(w - 135, 0, 120, bar_h),
        int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
        f"{fps:.1f} FPS",
    )

    # 左下角：单帧预测 vs 多帧联合判断对比角标（直观展示防误报效果）
    sub_h = max(30, int(h * 0.06))
    painter.fillRect(8, h - sub_h - 8, min(w - 16, 520), sub_h, QColor(15, 23, 42, 185))
    font_sub = QFont()
    font_sub.setPointSize(max(9, int(sub_h * 0.33)))
    painter.setFont(font_sub)
    painter.setPen(QColor(203, 213, 225))
    sub_text = (
        f"单帧: {decision.raw_pred_zh} ({decision.raw_confidence * 100:.0f}%)   "
        f"窗口异常帧占比: {decision.abnormal_ratio * 100:.0f}%"
    )
    if is_demo_untrained:
        sub_text += "  [演示主干]"
    painter.drawText(
        QRectF(16, h - sub_h - 8, min(w - 28, 508), sub_h),
        int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
        sub_text,
    )

    painter.end()
    return canvas


class VideoInferenceWorker(QThread):
    """独立推理线程：支持本地摄像头、视频文件与单张图像检测."""

    frame_ready = pyqtSignal(QImage, object, float)
    error_occurred = pyqtSignal(str)
    finished_stream = pyqtSignal()

    def __init__(
        self,
        warning_engine: SlidingWindowWarningEngine,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.warning_engine = warning_engine
        self.model: Optional[nn.Module] = None
        self.device: torch.device = torch.device("cpu")
        self.img_size: int = 224
        self.source: Union[int, str] = 0
        self.source_type: str = "camera"  # "camera" | "video" | "image"
        self.enable_gradcam: bool = False
        self.is_demo_untrained: bool = False
        self._running: bool = False

    def configure(
        self,
        model: nn.Module,
        device: torch.device,
        source: Union[int, str],
        source_type: str = "camera",
        img_size: int = 224,
        enable_gradcam: bool = False,
        is_demo_untrained: bool = False,
    ) -> None:
        self.model = model
        self.device = device
        self.source = source
        self.source_type = source_type
        self.img_size = img_size
        self.enable_gradcam = enable_gradcam
        self.is_demo_untrained = is_demo_untrained

    def stop(self) -> None:
        self._running = False
        self.wait(1500)

    def _infer_single_bgr(
        self,
        bgr_frame: np.ndarray,
        tf,
        cam_helper: Optional[GradCAM],
    ) -> tuple[np.ndarray, list[float]]:
        assert self.model is not None
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = tf(pil_img).unsqueeze(0).to(self.device)

        if self.enable_gradcam and cam_helper is not None:
            cam_map, _, probs_np = cam_helper.generate(tensor)
            vis_bgr = GradCAM.overlay_on_bgr(bgr_frame, cam_map, alpha=0.42)
            probs = probs_np.tolist()
        else:
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
            vis_bgr = bgr_frame

        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        return vis_rgb, probs

    def run(self) -> None:
        if self.model is None:
            self.error_occurred.emit("尚未加载模型权重，请先加载 .pth 权重文件或启用演示模型。")
            return

        self._running = True
        tf = build_transforms(img_size=self.img_size, is_train=False)
        cam_helper: Optional[GradCAM] = None
        try:
            target_layer = get_gradcam_target_layer(self.model)
            cam_helper = GradCAM(self.model, target_layer)
        except Exception:
            cam_helper = None

        try:
            if self.source_type == "image":
                bgr = cv2.imread(str(self.source))
                if bgr is None:
                    self.error_occurred.emit(f"无法读取图像文件: {self.source}")
                    return
                t0 = time.perf_counter()
                self.warning_engine.reset()
                vis_rgb, probs = self._infer_single_bgr(bgr, tf, cam_helper)
                # 单张图像测试时连续填充满足最小判定帧数，便于直观展示分类与风险等级
                decision = None
                for _ in range(self.warning_engine.cfg.min_frames):
                    decision = self.warning_engine.update(probs)
                assert decision is not None
                fps = 1.0 / max(1e-4, time.perf_counter() - t0)
                h, w, ch = vis_rgb.shape
                qimg = QImage(vis_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                hud_img = render_hud_on_qimage(qimg, decision, fps, self.is_demo_untrained)
                self.frame_ready.emit(hud_img, decision, fps)
                return

            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                self.error_occurred.emit(f"无法打开视频源: {self.source}")
                return

            video_fps = cap.get(cv2.CAP_PROP_FPS)
            frame_interval = (
                1.0 / video_fps if (self.source_type == "video" and 1.0 < video_fps <= 120.0) else 0.0
            )
            self.warning_engine.reset()
            ema_fps = 0.0

            while self._running:
                loop_start = time.perf_counter()
                ok, bgr_frame = cap.read()
                if not ok or bgr_frame is None:
                    break

                vis_rgb, probs = self._infer_single_bgr(bgr_frame, tf, cam_helper)
                decision = self.warning_engine.update(probs)

                inst_fps = 1.0 / max(1e-4, time.perf_counter() - loop_start)
                ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

                h, w, ch = vis_rgb.shape
                qimg = QImage(vis_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                hud_img = render_hud_on_qimage(qimg, decision, ema_fps, self.is_demo_untrained)
                self.frame_ready.emit(hud_img, decision, ema_fps)

                if frame_interval > 0:
                    elapsed = time.perf_counter() - loop_start
                    remain = frame_interval - elapsed
                    if remain > 0.002:
                        time.sleep(remain)

            cap.release()
        except Exception as exc:
            self.error_occurred.emit(f"推理过程发生异常: {exc}")
        finally:
            if cam_helper is not None:
                cam_helper.close()
            self._running = False
            self.finished_stream.emit()
