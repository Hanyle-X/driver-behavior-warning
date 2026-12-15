"""PyQt6 驾驶员异常行为分析与实时预警桌面系统主界面."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
import torch.nn as nn

from src.config import STATE_FARM_CLASSES
from src.models.factory import count_parameters, create_model, load_model_from_checkpoint
from src.ui.worker import VideoInferenceWorker
from src.utils.seed import select_device
from src.warning.sliding_window import (
    SlidingWindowConfig,
    SlidingWindowDecision,
    SlidingWindowWarningEngine,
)

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 10px;
    padding: 10px;
    font-weight: bold;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 7px 12px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #3b82f6;
}
QPushButton:disabled {
    background-color: #334155;
    color: #64748b;
}
QPushButton#dangerBtn {
    background-color: #dc2626;
}
QPushButton#dangerBtn:hover {
    background-color: #ef4444;
}
QPushButton#secondaryBtn {
    background-color: #334155;
}
QPushButton#secondaryBtn:hover {
    background-color: #475569;
}
QComboBox, QSpinBox {
    background-color: #0f172a;
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 4px 8px;
    color: #f8fafc;
}
QProgressBar {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 4px;
    text-align: center;
    color: #f8fafc;
    height: 16px;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 3px;
}
QTableWidget {
    background-color: #0f172a;
    border: 1px solid #334155;
    gridline-color: #1e293b;
    color: #e2e8f0;
    font-size: 12px;
}
QHeaderView::section {
    background-color: #1e293b;
    color: #93c5fd;
    padding: 5px;
    border: 1px solid #334155;
    font-weight: bold;
}
"""


class DriverWarningMainWindow(QMainWindow):
    """驾驶员异常行为分析与多帧联合预警系统主窗口."""

    def __init__(self, default_checkpoint: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("基于深度学习的驾驶员异常行为分析与预警系统 (MobileNetV3-CBAM)")
        self.resize(1380, 860)
        self.setStyleSheet(DARK_STYLESHEET)

        self.warning_engine = SlidingWindowWarningEngine(SlidingWindowConfig())
        self.worker = VideoInferenceWorker(self.warning_engine, self)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.error_occurred.connect(self._on_worker_error)
        self.worker.finished_stream.connect(self._on_stream_finished)

        self.model: Optional[nn.Module] = None
        self.model_img_size: int = 224
        self.model_name: str = "未加载"
        self.is_demo_untrained: bool = False
        self.current_qimage: Optional[QImage] = None

        self._class_bars: List[QProgressBar] = []
        self._build_ui()
        self._try_autoload_checkpoint(default_checkpoint)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # 顶部实时预警状态横幅
        self.banner_label = QLabel("系统就绪 · 请加载模型权重 (.pth) 或点击「体验演示模型」开始监测")
        self.banner_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner_label.setMinimumHeight(46)
        self._set_banner_style(level=0, custom_bg="#1e293b")
        root_layout.addWidget(self.banner_label)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter, stretch=1)

        # ================= 左侧：视频监控画布与核心状态指标 =================
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 6, 0)

        self.video_label = QLabel("等待视频流输入\n\n支持：摄像头实时监测 / 视频文件分析 / 单张图像测试")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(720, 520)
        self.video_label.setStyleSheet(
            "background-color: #020617; border: 2px solid #334155; border-radius: 10px; "
            "color: #64748b; font-size: 16px;"
        )
        left_layout.addWidget(self.video_label, stretch=1)

        # 底部指标卡片栏
        metrics_group = QGroupBox("实时推理与多帧联合决策状态")
        metrics_grid = QGridLayout(metrics_group)
        self.lbl_model_info = QLabel("模型: 未加载")
        self.lbl_fps = QLabel("推理帧率: -- FPS")
        self.lbl_raw_pred = QLabel("单帧识别: --")
        self.lbl_win_pred = QLabel("多帧联合决策: --")
        self.lbl_win_ratio = QLabel("窗口异常帧占比: 0.0%")
        self.bar_abnormal_ratio = QProgressBar()
        self.bar_abnormal_ratio.setRange(0, 100)
        self.bar_abnormal_ratio.setValue(0)
        self.bar_abnormal_ratio.setFormat("窗口异常占比 %p% (触发阈值 65%)")

        metrics_grid.addWidget(self.lbl_model_info, 0, 0)
        metrics_grid.addWidget(self.lbl_fps, 0, 1)
        metrics_grid.addWidget(self.lbl_raw_pred, 0, 2)
        metrics_grid.addWidget(self.lbl_win_pred, 1, 0)
        metrics_grid.addWidget(self.lbl_win_ratio, 1, 1)
        metrics_grid.addWidget(self.bar_abnormal_ratio, 1, 2)
        left_layout.addWidget(metrics_group)

        splitter.addWidget(left_panel)

        # ================= 右侧：控制面板、概率分布与预警日志 =================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(8)

        # 1. 模型与视频源控制
        ctrl_group = QGroupBox("1. 模型加载与视频源控制")
        ctrl_grid = QGridLayout(ctrl_group)

        self.btn_load_ckpt = QPushButton("加载训练权重 (.pth)")
        self.btn_load_ckpt.clicked.connect(self._on_load_checkpoint)

        self.btn_load_demo = QPushButton("体验演示模型")
        self.btn_load_demo.setObjectName("secondaryBtn")
        self.btn_load_demo.setToolTip("在未下载云端训练权重前，可先加载 MobileNetV3+CBAM 结构体验界面与摄像头")
        self.btn_load_demo.clicked.connect(self._on_load_demo_model)

        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "mps", "cuda", "cpu"])

        self.chk_gradcam = QCheckBox("叠加 Grad-CAM 注意力热力图")
        self.chk_gradcam.toggled.connect(self._on_toggle_gradcam)
        self.chk_sound = QCheckBox("开启警报提示音")
        self.chk_sound.setChecked(True)

        self.btn_cam = QPushButton("启动摄像头")
        self.btn_cam.clicked.connect(self._on_start_camera)
        self.btn_video = QPushButton("打开视频文件")
        self.btn_video.clicked.connect(self._on_open_video)
        self.btn_image = QPushButton("测试单张图片")
        self.btn_image.setObjectName("secondaryBtn")
        self.btn_image.clicked.connect(self._on_open_image)
        self.btn_stop = QPushButton("停止监测")
        self.btn_stop.setObjectName("dangerBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop_stream)

        ctrl_grid.addWidget(self.btn_load_ckpt, 0, 0, 1, 2)
        ctrl_grid.addWidget(self.btn_load_demo, 0, 2)
        ctrl_grid.addWidget(self.combo_device, 0, 3)
        ctrl_grid.addWidget(self.chk_gradcam, 1, 0, 1, 2)
        ctrl_grid.addWidget(self.chk_sound, 1, 2, 1, 2)
        ctrl_grid.addWidget(self.btn_cam, 2, 0)
        ctrl_grid.addWidget(self.btn_video, 2, 1)
        ctrl_grid.addWidget(self.btn_image, 2, 2)
        ctrl_grid.addWidget(self.btn_stop, 2, 3)
        right_layout.addWidget(ctrl_group)

        # 2. 滑动窗口多帧预警参数调节
        win_group = QGroupBox("2. 滑动窗口多帧联合判断参数")
        win_grid = QGridLayout(win_group)

        self.spin_win_size = QSpinBox()
        self.spin_win_size.setRange(5, 60)
        self.spin_win_size.setValue(self.warning_engine.cfg.window_size)
        self.spin_win_size.setSuffix(" 帧")
        self.spin_win_size.valueChanged.connect(self._on_warning_params_changed)

        self.slider_trigger = QSlider(Qt.Orientation.Horizontal)
        self.slider_trigger.setRange(35, 95)
        self.slider_trigger.setValue(int(self.warning_engine.cfg.trigger_ratio * 100))
        self.slider_trigger.valueChanged.connect(self._on_warning_params_changed)
        self.lbl_trigger_val = QLabel("65%")

        self.slider_prob = QSlider(Qt.Orientation.Horizontal)
        self.slider_prob.setRange(35, 95)
        self.slider_prob.setValue(int(self.warning_engine.cfg.prob_thresh * 100))
        self.slider_prob.valueChanged.connect(self._on_warning_params_changed)
        self.lbl_prob_val = QLabel("58%")

        win_grid.addWidget(QLabel("滑动窗口长度 N:"), 0, 0)
        win_grid.addWidget(self.spin_win_size, 0, 1)
        win_grid.addWidget(QLabel("异常帧占比阈值:"), 1, 0)
        win_grid.addWidget(self.slider_trigger, 1, 1)
        win_grid.addWidget(self.lbl_trigger_val, 1, 2)
        win_grid.addWidget(QLabel("平滑异常概率阈值:"), 2, 0)
        win_grid.addWidget(self.slider_prob, 2, 1)
        win_grid.addWidget(self.lbl_prob_val, 2, 2)
        right_layout.addWidget(win_group)

        # 3. 10 类行为窗口平滑概率条
        prob_group = QGroupBox("3. 10 类驾驶行为平滑概率分布")
        prob_grid = QGridLayout(prob_group)
        prob_grid.setVerticalSpacing(4)
        for idx, info in enumerate(STATE_FARM_CLASSES):
            lbl = QLabel(f"{info.code} {info.name_zh}")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat("%p%")
            if idx == 0:
                bar.setStyleSheet("QProgressBar::chunk { background-color: #22c55e; }")
            elif info.base_risk_level >= 3:
                bar.setStyleSheet("QProgressBar::chunk { background-color: #ef4444; }")
            else:
                bar.setStyleSheet("QProgressBar::chunk { background-color: #f59e0b; }")
            prob_grid.addWidget(lbl, idx, 0)
            prob_grid.addWidget(bar, idx, 1)
            self._class_bars.append(bar)
        right_layout.addWidget(prob_group)

        # 4. 预警事件记录表
        log_group = QGroupBox("4. 异常行为预警事件记录")
        log_layout = QVBoxLayout(log_group)
        self.table_events = QTableWidget(0, 6)
        self.table_events.setHorizontalHeaderLabels(
            ["序号", "触发时间", "异常行为", "峰值概率", "预警等级", "持续(s)"]
        )
        self.table_events.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_events.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        log_layout.addWidget(self.table_events)

        log_btn_row = QHBoxLayout()
        self.btn_export_csv = QPushButton("导出预警日志 (CSV)")
        self.btn_export_csv.setObjectName("secondaryBtn")
        self.btn_export_csv.clicked.connect(self._on_export_events)
        self.btn_clear_log = QPushButton("清空日志")
        self.btn_clear_log.setObjectName("secondaryBtn")
        self.btn_clear_log.clicked.connect(self._on_clear_events)
        log_btn_row.addWidget(self.btn_export_csv)
        log_btn_row.addWidget(self.btn_clear_log)
        log_layout.addLayout(log_btn_row)
        right_layout.addWidget(log_group, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setSizes([830, 520])

    def _set_banner_style(self, level: int, custom_bg: Optional[str] = None) -> None:
        if custom_bg:
            bg, border = custom_bg, "#475569"
        elif level >= 3:
            bg, border = "#991b1b", "#ef4444"
        elif level == 2:
            bg, border = "#9a3412", "#f97316"
        elif level == 1:
            bg, border = "#854d0e", "#eab308"
        else:
            bg, border = "#14532d", "#22c55e"
        self.banner_label.setStyleSheet(
            f"background-color: {bg}; border: 2px solid {border}; border-radius: 8px; "
            "color: #ffffff; font-size: 16px; font-weight: bold; padding: 6px;"
        )

    def _try_autoload_checkpoint(self, explicit_ckpt: Optional[str]) -> None:
        candidates = []
        if explicit_ckpt:
            candidates.append(Path(explicit_ckpt))
        candidates.extend(
            [
                Path("outputs/mobilenet_v3_large_cbam/best.pth"),
                Path("weights/best.pth"),
                Path("checkpoints/best.pth"),
            ]
        )
        for path in candidates:
            if path.exists():
                self._load_checkpoint_file(path)
                break

    def _load_checkpoint_file(self, path: Path) -> None:
        try:
            device = select_device(self.combo_device.currentText())
            model, meta = load_model_from_checkpoint(path, device=device)
            self.model = model
            self.model_name = str(meta.get("model_name", "mobilenet_v3_large_cbam"))
            self.model_img_size = int(meta.get("img_size", 224))
            self.is_demo_untrained = False

            p_info = count_parameters(model)
            acc_val = meta.get("best_val_acc")
            acc_str = f" | Val Acc {float(acc_val) * 100:.2f}%" if acc_val is not None else ""
            self.lbl_model_info.setText(
                f"模型: {self.model_name} ({p_info['total_params_m']:.2f}M, {device}{acc_str})"
            )
            self.banner_label.setText(
                f"已加载权重: {path.name} ({self.model_name}) · 请选择摄像头或视频文件开始监测"
            )
            self._set_banner_style(level=0)
        except Exception as exc:
            QMessageBox.critical(self, "加载权重失败", f"无法加载权重文件:\n{exc}")

    def _on_load_checkpoint(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择训练好的 PyTorch 权重文件", "", "PyTorch Weights (*.pth *.pt)"
        )
        if file_path:
            self._load_checkpoint_file(Path(file_path))

    def _on_load_demo_model(self) -> None:
        """未下载云端权重时，使用本地构建的 MobileNetV3+CBAM 架构体验完整实时检测与界面流程."""
        try:
            device = select_device(self.combo_device.currentText())
            model = create_model("mobilenet_v3_large_cbam", pretrained=False).to(device)
            model.eval()
            self.model = model
            self.model_name = "mobilenet_v3_large_cbam (演示)"
            self.model_img_size = 224
            self.is_demo_untrained = True
            p_info = count_parameters(model)
            self.lbl_model_info.setText(
                f"模型: {self.model_name} ({p_info['total_params_m']:.2f}M, {device})"
            )
            self.banner_label.setText(
                "已加载 MobileNetV3+CBAM 演示结构（未加载训练权重）· 可直接测试摄像头/视频流与预警面板"
            )
            self._set_banner_style(level=1)
        except Exception as exc:
            QMessageBox.critical(self, "初始化失败", str(exc))

    def _start_worker(self, source, source_type: str) -> None:
        if self.model is None:
            QMessageBox.warning(
                self,
                "请先加载模型",
                "请先点击「加载训练权重 (.pth)」加载 Colab 训练好的模型，\n或点击「体验演示模型」预览界面功能。",
            )
            return
        if self.worker.isRunning():
            self.worker.stop()

        device = select_device(self.combo_device.currentText())
        self.model.to(device)
        self.worker.configure(
            model=self.model,
            device=device,
            source=source,
            source_type=source_type,
            img_size=self.model_img_size,
            enable_gradcam=self.chk_gradcam.isChecked(),
            is_demo_untrained=self.is_demo_untrained,
        )
        self.btn_stop.setEnabled(True)
        self.worker.start()

    def _on_start_camera(self) -> None:
        self._start_worker(0, "camera")

    def _on_open_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择驾驶员监控视频文件", "", "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if file_path:
            self._start_worker(file_path, "video")

    def _on_open_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择测试图片", "", "Images (*.jpg *.jpeg *.png *.bmp)"
        )
        if file_path:
            self._start_worker(file_path, "image")

    def _on_stop_stream(self) -> None:
        if self.worker.isRunning():
            self.worker.stop()
        self.btn_stop.setEnabled(False)

    def _on_toggle_gradcam(self, checked: bool) -> None:
        self.worker.enable_gradcam = checked

    def _on_warning_params_changed(self) -> None:
        win_sz = self.spin_win_size.value()
        trig = self.slider_trigger.value() / 100.0
        prob = self.slider_prob.value() / 100.0
        self.lbl_trigger_val.setText(f"{int(trig * 100)}%")
        self.lbl_prob_val.setText(f"{int(prob * 100)}%")
        self.bar_abnormal_ratio.setFormat(f"窗口异常占比 %p% (触发阈值 {int(trig * 100)}%)")
        self.warning_engine.update_config(
            window_size=win_sz,
            min_frames=max(3, win_sz // 2),
            trigger_ratio=trig,
            prob_thresh=prob,
        )

    def _on_frame_ready(self, qimg: QImage, decision_obj: object, fps: float) -> None:
        assert isinstance(decision_obj, SlidingWindowDecision)
        decision = decision_obj
        self.current_qimage = qimg

        scaled = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled)

        # 更新指标区
        self.lbl_fps.setText(f"推理帧率: {fps:.1f} FPS")
        self.lbl_raw_pred.setText(
            f"单帧识别: {decision.raw_pred_code} {decision.raw_pred_zh} ({decision.raw_confidence * 100:.1f}%)"
        )
        self.lbl_win_pred.setText(
            f"多帧联合决策: {decision.window_pred_code} {decision.window_pred_zh}"
        )
        ratio_pct = int(round(decision.abnormal_ratio * 100))
        self.lbl_win_ratio.setText(f"窗口异常帧占比: {decision.abnormal_ratio * 100:.1f}%")
        self.bar_abnormal_ratio.setValue(ratio_pct)

        if decision.is_warning:
            self.bar_abnormal_ratio.setStyleSheet(
                "QProgressBar::chunk { background-color: #ef4444; }"
            )
            self.banner_label.setText(
                f"⚠️ {decision.risk_label} | 检测到「{decision.window_pred_zh}」 | "
                f"窗口平滑异常概率 {decision.abnormal_prob * 100:.1f}% | "
                f"已持续 {decision.active_duration_sec:.1f} 秒，请立即专注驾驶！"
            )
            self._set_banner_style(level=decision.risk_level)
            if decision.newly_triggered and self.chk_sound.isChecked():
                QApplication.beep()
        else:
            self.bar_abnormal_ratio.setStyleSheet(
                "QProgressBar::chunk { background-color: #22c55e; }"
            )
            self.banner_label.setText(
                f"✓ 正常安全驾驶 | 安全置信度 {decision.window_confidence * 100:.1f}% | "
                f"滑动窗口多帧滤波运行中 ({decision.window_fill[0]}/{decision.window_fill[1]})"
            )
            self._set_banner_style(level=0)

        # 更新 10 类概率进度条
        for idx, prob in enumerate(decision.smoothed_probs):
            if idx < len(self._class_bars):
                self._class_bars[idx].setValue(int(round(prob * 100)))

        self._refresh_event_table()

    def _refresh_event_table(self) -> None:
        events = self.warning_engine.events
        self.table_events.setRowCount(len(events))
        for row_idx, ev in enumerate(reversed(events)):
            items = [
                str(ev.event_id),
                ev.start_time,
                f"{ev.behavior_code} {ev.behavior_zh}",
                f"{ev.peak_abnormal_prob * 100:.1f}%",
                ev.risk_label,
                f"{ev.duration_sec:.1f}",
            ]
            for col_idx, text in enumerate(items):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if ev.risk_level >= 3:
                    cell.setForeground(QColor("#fca5a5"))
                elif ev.risk_level == 2:
                    cell.setForeground(QColor("#fdba74"))
                self.table_events.setItem(row_idx, col_idx, cell)

    def _on_export_events(self) -> None:
        if not self.warning_engine.events:
            QMessageBox.information(self, "提示", "当前暂无异常预警事件可导出。")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "导出预警日志 CSV", "warning_events.csv", "CSV Files (*.csv)"
        )
        if save_path:
            cnt = self.warning_engine.export_events_csv(save_path)
            QMessageBox.information(self, "导出成功", f"已成功导出 {cnt} 条预警记录至:\n{save_path}")

    def _on_clear_events(self) -> None:
        self.warning_engine.clear_events()
        self.table_events.setRowCount(0)

    def _on_worker_error(self, msg: str) -> None:
        self.btn_stop.setEnabled(False)
        QMessageBox.warning(self, "运行提示", msg)

    def _on_stream_finished(self) -> None:
        self.btn_stop.setEnabled(False)

    def closeEvent(self, event) -> None:
        if self.worker.isRunning():
            self.worker.stop()
        super().closeEvent(event)
