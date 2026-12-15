"""
基于滑动窗口与双阈值迟滞机制的多帧联合判断预警引擎.

设计动机（毕业论文核心预警机制）：
单帧图像分类容易受到光照突变、肢体短暂遮挡或过渡动作影响产生瞬时跳变（单帧误报）。
本模块维护长度为 N 的时间滑动窗口 W_t，融合两重约束进行联合决策：
1. 时序指数加权概率平滑：计算窗口内 10 类行为的加权平均概率分布 P_bar，抑制单帧噪声峰值；
2. 异常帧一致性投票占比：统计窗口内有效异常帧比例 r_abn = (1/|W|) * sum(I(y_i != c0 & conf_i >= tau_conf))；
3. 双阈值迟滞状态机 (Hysteresis)：触发阈值 trigger_ratio > 解除阈值 clear_ratio，避免临界状态下警报高频闪烁；
4. 动态风险分级：结合行为固有危险度与持续异常时长动态升级 1~3 级预警。
"""

from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, List, Optional, Sequence, Tuple

from src.config import INDEX_TO_INFO, NUM_CLASSES, RISK_LEVEL_LABELS


@dataclass
class SlidingWindowConfig:
    """滑动窗口多帧联合预警超参数."""

    window_size: int = 15
    min_frames: int = 8
    frame_conf_thresh: float = 0.50
    prob_thresh: float = 0.58
    trigger_ratio: float = 0.65
    clear_ratio: float = 0.30
    decay_factor: float = 0.92
    escalate_seconds: float = 3.0


@dataclass
class WarningEventRecord:
    """单次异常行为预警事件日志记录."""

    event_id: int
    start_time: str
    behavior_code: str
    behavior_zh: str
    peak_abnormal_prob: float
    peak_ratio: float
    risk_level: int
    risk_label: str
    duration_sec: float


@dataclass
class SlidingWindowDecision:
    """每一帧经过滑动窗口联合判断后的输出状态."""

    # 单帧原始结果
    raw_pred_idx: int
    raw_pred_code: str
    raw_pred_zh: str
    raw_confidence: float

    # 滑动窗口融合结果
    smoothed_probs: List[float]
    window_pred_idx: int
    window_pred_code: str
    window_pred_zh: str
    window_confidence: float
    abnormal_prob: float
    abnormal_ratio: float
    window_fill: Tuple[int, int]

    # 预警状态机结果
    is_warning: bool
    newly_triggered: bool
    risk_level: int
    risk_label: str
    active_duration_sec: float


class SlidingWindowWarningEngine:
    """滑动窗口多帧联合判断预警状态机."""

    def __init__(self, config: Optional[SlidingWindowConfig] = None) -> None:
        self.cfg = config or SlidingWindowConfig()
        self._validate_config()
        self._prob_window: Deque[List[float]] = deque(maxlen=self.cfg.window_size)
        self._vote_window: Deque[int] = deque(maxlen=self.cfg.window_size)

        self._warning_active: bool = False
        self._active_start_ts: float = 0.0
        self._last_ts: float = 0.0
        self._event_counter: int = 0
        self.events: List[WarningEventRecord] = []
        self._current_event: Optional[WarningEventRecord] = None

    def _validate_config(self) -> None:
        if self.cfg.window_size < 3:
            raise ValueError("window_size 至少为 3")
        self.cfg.min_frames = min(max(1, self.cfg.min_frames), self.cfg.window_size)
        if self.cfg.clear_ratio >= self.cfg.trigger_ratio:
            self.cfg.clear_ratio = max(0.05, self.cfg.trigger_ratio - 0.20)

    def update_config(
        self,
        window_size: Optional[int] = None,
        min_frames: Optional[int] = None,
        frame_conf_thresh: Optional[float] = None,
        prob_thresh: Optional[float] = None,
        trigger_ratio: Optional[float] = None,
        clear_ratio: Optional[float] = None,
    ) -> None:
        """支持在 PyQt6 界面运行过程中动态调节滑动窗口参数."""
        if window_size is not None and window_size != self.cfg.window_size:
            self.cfg.window_size = int(window_size)
            self._prob_window = deque(list(self._prob_window)[-self.cfg.window_size :], maxlen=self.cfg.window_size)
            self._vote_window = deque(list(self._vote_window)[-self.cfg.window_size :], maxlen=self.cfg.window_size)
        if min_frames is not None:
            self.cfg.min_frames = int(min_frames)
        if frame_conf_thresh is not None:
            self.cfg.frame_conf_thresh = float(frame_conf_thresh)
        if prob_thresh is not None:
            self.cfg.prob_thresh = float(prob_thresh)
        if trigger_ratio is not None:
            self.cfg.trigger_ratio = float(trigger_ratio)
        if clear_ratio is not None:
            self.cfg.clear_ratio = float(clear_ratio)
        self._validate_config()

    def reset(self) -> None:
        """清空窗口缓存与当前激活预警状态（保留历史事件或按需清理）."""
        self._prob_window.clear()
        self._vote_window.clear()
        self._warning_active = False
        self._active_start_ts = 0.0
        self._current_event = None

    def clear_events(self) -> None:
        """清空历史预警记录列表."""
        self.events.clear()
        self._event_counter = 0
        self._current_event = None

    def update(
        self,
        probs: Sequence[float],
        timestamp: Optional[float] = None,
    ) -> SlidingWindowDecision:
        """
        输入当前帧的 10 类归一化概率向量，返回多帧联合预警决策结果.
        """
        if len(probs) != NUM_CLASSES:
            raise ValueError(f"概率向量长度应为 {NUM_CLASSES}，实际收到 {len(probs)}")

        now = float(timestamp) if timestamp is not None else datetime.now().timestamp()
        self._last_ts = now
        p_list = [float(x) for x in probs]

        # 1. 单帧原始预测与异常投票判定
        raw_idx = max(range(NUM_CLASSES), key=lambda i: p_list[i])
        raw_conf = p_list[raw_idx]
        raw_abn_prob = 1.0 - p_list[0]
        is_frame_abnormal = int(
            (raw_idx != 0 and raw_conf >= self.cfg.frame_conf_thresh) or (raw_abn_prob >= 0.78)
        )

        self._prob_window.append(p_list)
        self._vote_window.append(is_frame_abnormal)

        # 2. 滑动窗口内时序衰减加权概率均值
        win_len = len(self._prob_window)
        weights = [self.cfg.decay_factor ** (win_len - 1 - k) for k in range(win_len)]
        w_sum = sum(weights)
        smoothed = [0.0] * NUM_CLASSES
        for w, frame_p in zip(weights, self._prob_window):
            for c in range(NUM_CLASSES):
                smoothed[c] += w * frame_p[c]
        smoothed = [val / w_sum for val in smoothed]

        abnormal_prob = max(0.0, min(1.0, 1.0 - smoothed[0]))
        abnormal_ratio = sum(self._vote_window) / float(win_len)

        # 异常主导类别（c1 ~ c9 中平滑概率最高者）
        dominant_abn_idx = max(range(1, NUM_CLASSES), key=lambda i: smoothed[i])
        overall_smooth_idx = max(range(NUM_CLASSES), key=lambda i: smoothed[i])

        # 3. 双阈值迟滞状态转移
        newly_triggered = False
        if not self._warning_active:
            if (
                win_len >= self.cfg.min_frames
                and abnormal_ratio >= self.cfg.trigger_ratio
                and abnormal_prob >= self.cfg.prob_thresh
            ):
                self._warning_active = True
                newly_triggered = True
                self._active_start_ts = now
        else:
            if (
                abnormal_ratio <= self.cfg.clear_ratio
                and abnormal_prob < self.cfg.prob_thresh * 0.85
            ):
                if self._current_event is not None:
                    self._current_event.duration_sec = round(
                        max(0.1, now - self._active_start_ts), 2
                    )
                self._warning_active = False
                self._current_event = None

        # 4. 风险等级与输出类别确定
        if self._warning_active:
            active_dur = max(0.0, now - self._active_start_ts)
            win_idx = dominant_abn_idx
            win_info = INDEX_TO_INFO[win_idx]
            win_conf = smoothed[win_idx]

            risk_level = win_info.base_risk_level
            if active_dur >= self.cfg.escalate_seconds and risk_level < 3:
                risk_level += 1
            risk_label = RISK_LEVEL_LABELS[risk_level]

            if newly_triggered or self._current_event is None:
                self._event_counter += 1
                time_str = datetime.fromtimestamp(now).strftime("%H:%M:%S")
                rec = WarningEventRecord(
                    event_id=self._event_counter,
                    start_time=time_str,
                    behavior_code=win_info.code,
                    behavior_zh=win_info.name_zh,
                    peak_abnormal_prob=round(abnormal_prob, 4),
                    peak_ratio=round(abnormal_ratio, 4),
                    risk_level=risk_level,
                    risk_label=risk_label,
                    duration_sec=round(active_dur, 2),
                )
                self.events.append(rec)
                self._current_event = rec
            else:
                # 持续异常期间动态更新峰值、主导类别与持续时长
                self._current_event.behavior_code = win_info.code
                self._current_event.behavior_zh = win_info.name_zh
                self._current_event.peak_abnormal_prob = round(
                    max(self._current_event.peak_abnormal_prob, abnormal_prob), 4
                )
                self._current_event.peak_ratio = round(
                    max(self._current_event.peak_ratio, abnormal_ratio), 4
                )
                self._current_event.risk_level = max(self._current_event.risk_level, risk_level)
                self._current_event.risk_label = RISK_LEVEL_LABELS[self._current_event.risk_level]
                self._current_event.duration_sec = round(active_dur, 2)
        else:
            active_dur = 0.0
            win_idx = 0 if overall_smooth_idx == 0 else 0  # 未达多帧预警阈值前稳定输出安全状态，抑制单帧抖动误报
            win_info = INDEX_TO_INFO[0]
            win_conf = smoothed[0]
            risk_level = 0
            risk_label = RISK_LEVEL_LABELS[0]

        raw_info = INDEX_TO_INFO[raw_idx]
        return SlidingWindowDecision(
            raw_pred_idx=raw_idx,
            raw_pred_code=raw_info.code,
            raw_pred_zh=raw_info.name_zh,
            raw_confidence=raw_conf,
            smoothed_probs=smoothed,
            window_pred_idx=win_idx,
            window_pred_code=win_info.code,
            window_pred_zh=win_info.name_zh,
            window_confidence=win_conf,
            abnormal_prob=abnormal_prob,
            abnormal_ratio=abnormal_ratio,
            window_fill=(win_len, self.cfg.window_size),
            is_warning=self._warning_active,
            newly_triggered=newly_triggered,
            risk_level=risk_level,
            risk_label=risk_label,
            active_duration_sec=active_dur,
        )

    def export_events_csv(self, save_path: str | Path) -> int:
        """导出历史预警记录为 CSV 文件."""
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "event_id",
            "start_time",
            "behavior_code",
            "behavior_zh",
            "peak_abnormal_prob",
            "peak_ratio",
            "risk_level",
            "risk_label",
            "duration_sec",
        ]
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for ev in self.events:
                writer.writerow(
                    {
                        "event_id": ev.event_id,
                        "start_time": ev.start_time,
                        "behavior_code": ev.behavior_code,
                        "behavior_zh": ev.behavior_zh,
                        "peak_abnormal_prob": f"{ev.peak_abnormal_prob * 100:.1f}%",
                        "peak_ratio": f"{ev.peak_ratio * 100:.1f}%",
                        "risk_level": ev.risk_level,
                        "risk_label": ev.risk_label,
                        "duration_sec": ev.duration_sec,
                    }
                )
        return len(self.events)
