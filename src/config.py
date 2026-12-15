"""全局类别定义、风险等级映射与配置读取工具."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml
except ImportError:  # pragma: no cover - fallback when PyYAML is not installed
    yaml = None


@dataclass(frozen=True)
class BehaviorClassInfo:
    """State Farm 驾驶员行为类别元数据."""

    index: int
    code: str
    name_en: str
    name_zh: str
    is_abnormal: bool
    base_risk_level: int  # 0: 正常, 1: 低风险提示, 2: 中风险预警, 3: 高危警报


STATE_FARM_CLASSES: List[BehaviorClassInfo] = [
    BehaviorClassInfo(0, "c0", "Safe driving", "安全驾驶", False, 0),
    BehaviorClassInfo(1, "c1", "Texting - right", "右手发短信/打字", True, 3),
    BehaviorClassInfo(2, "c2", "Talking on the phone - right", "右手接打电话", True, 2),
    BehaviorClassInfo(3, "c3", "Texting - left", "左手发短信/打字", True, 3),
    BehaviorClassInfo(4, "c4", "Talking on the phone - left", "左手接打电话", True, 2),
    BehaviorClassInfo(5, "c5", "Operating the radio", "操作中控/收音机", True, 2),
    BehaviorClassInfo(6, "c6", "Drinking", "饮水/喝饮料", True, 1),
    BehaviorClassInfo(7, "c7", "Reaching behind", "转身向后拿取物品", True, 3),
    BehaviorClassInfo(8, "c8", "Hair and makeup", "整理仪容/化妆", True, 2),
    BehaviorClassInfo(9, "c9", "Talking to passenger", "转头与乘客交谈", True, 2),
]

NUM_CLASSES: int = len(STATE_FARM_CLASSES)
CLASS_CODES: List[str] = [c.code for c in STATE_FARM_CLASSES]
CLASS_NAMES_EN: List[str] = [c.name_en for c in STATE_FARM_CLASSES]
CLASS_NAMES_ZH: List[str] = [c.name_zh for c in STATE_FARM_CLASSES]
CODE_TO_INDEX: Dict[str, int] = {c.code: c.index for c in STATE_FARM_CLASSES}
INDEX_TO_INFO: Dict[int, BehaviorClassInfo] = {c.index: c for c in STATE_FARM_CLASSES}

RISK_LEVEL_LABELS: Dict[int, str] = {
    0: "正常驾驶",
    1: "一级提示（轻度分心）",
    2: "二级预警（中度分心）",
    3: "三级警报（高危异常）",
}


def load_yaml_config(config_path: str | Path) -> Dict[str, Any]:
    """加载 YAML 配置文件."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    if yaml is None:
        raise RuntimeError("未安装 PyYAML，请执行 pip install PyYAML")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data
