"""核心纯 Python 逻辑与全仓代码语法/笔记本完整性自动化单元测试."""

from __future__ import annotations

import ast
import csv
import json
import py_compile
import tempfile
import unittest
from pathlib import Path

from src.config import CLASS_CODES, NUM_CLASSES
from src.data.split_by_driver import save_split_files
from src.warning.sliding_window import SlidingWindowConfig, SlidingWindowWarningEngine

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRepositoryIntegrity(unittest.TestCase):
    """验证所有 Python 源码语法编译通过且 Colab Notebook 结构合法."""

    def test_all_python_files_compile(self) -> None:
        py_files = list(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 15)
        for py_file in py_files:
            if ".venv" in py_file.parts:
                continue
            py_compile.compile(str(py_file), doraise=True)

    def test_colab_notebook_valid_and_parsable(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "train_colab.ipynb"
        self.assertTrue(nb_path.exists(), "缺少 Colab 训练笔记本")
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        self.assertGreaterEqual(len(data["cells"]), 7)

        for idx, cell in enumerate(data["cells"]):
            if cell["cell_type"] == "code":
                lines = []
                skip_cont = False
                for raw_line in cell["source"]:
                    stripped = raw_line.lstrip()
                    if skip_cont:
                        skip_cont = raw_line.rstrip().endswith("\\")
                        continue
                    if stripped.startswith(("!", "%")):
                        indent = raw_line[: len(raw_line) - len(stripped)]
                        skip_cont = raw_line.rstrip().endswith("\\")
                        lines.append(f"{indent}pass\n")
                    else:
                        lines.append(raw_line)
                code_str = "".join(lines)
                ast.parse(code_str, filename=f"notebook_cell_{idx}")


class TestDriverDisjointSplit(unittest.TestCase):
    """验证按驾驶员 ID 分组分层划分严格零泄漏且覆盖全部 10 个类别."""

    def test_zero_driver_overlap_and_all_classes_covered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_file = tmp_path / "driver_imgs_list.csv"
            # 模拟 15 名驾驶员，每人包含 c0~c9 各若干帧
            with csv_file.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["subject", "classname", "img"])
                writer.writeheader()
                for d_idx in range(15):
                    subj = f"p{d_idx:03d}"
                    for cls_code in CLASS_CODES:
                        for img_i in range(4):
                            writer.writerow(
                                {
                                    "subject": subj,
                                    "classname": cls_code,
                                    "img": f"img_{d_idx}_{cls_code}_{img_i}.jpg",
                                }
                            )

            splits_dir = tmp_path / "splits"
            summary = save_split_files(csv_file, splits_dir, val_driver_ratio=0.2, seed=42)

            self.assertEqual(summary["driver_overlap"], 0)
            train_drivers = set(summary["train_drivers"])
            val_drivers = set(summary["val_drivers"])
            self.assertEqual(len(train_drivers & val_drivers), 0)
            self.assertEqual(len(val_drivers), 3)
            self.assertEqual(len(train_drivers), 12)

            for cls_code in CLASS_CODES:
                self.assertGreater(summary["train_class_counts"][cls_code], 0)
                self.assertGreater(summary["val_class_counts"][cls_code], 0)


class TestSlidingWindowWarningEngine(unittest.TestCase):
    """验证滑动窗口多帧联合判断的防单帧误报、持续触发、迟滞恢复与风险升级能力."""

    @staticmethod
    def _make_probs(target_cls: int, conf: float = 0.88) -> list[float]:
        rem = (1.0 - conf) / (NUM_CLASSES - 1)
        probs = [rem] * NUM_CLASSES
        probs[target_cls] = conf
        return probs

    def test_single_frame_glitch_does_not_trigger_false_alarm(self) -> None:
        engine = SlidingWindowWarningEngine(
            SlidingWindowConfig(window_size=10, min_frames=6, trigger_ratio=0.65, clear_ratio=0.30)
        )
        safe_p = self._make_probs(0, 0.90)
        glitch_p = self._make_probs(1, 0.92)  # 单帧误检为右手发短信

        for step in range(8):
            p = glitch_p if step in (3, 6) else safe_p
            decision = engine.update(p, timestamp=1000.0 + step * 0.1)
            self.assertFalse(decision.is_warning, "偶发 1~2 帧跳变不应触发误报")
        self.assertEqual(len(engine.events), 0)

    def test_sustained_abnormal_triggers_and_hysteresis_recovers(self) -> None:
        engine = SlidingWindowWarningEngine(
            SlidingWindowConfig(
                window_size=10,
                min_frames=6,
                trigger_ratio=0.65,
                clear_ratio=0.30,
                escalate_seconds=3.0,
            )
        )
        texting_p = self._make_probs(1, 0.90)  # c1: 右手发短信（高危 base=3）
        safe_p = self._make_probs(0, 0.92)

        triggered = False
        for i in range(10):
            dec = engine.update(texting_p, timestamp=2000.0 + i * 0.2)
            if dec.is_warning:
                triggered = True
                self.assertEqual(dec.window_pred_code, "c1")
                self.assertEqual(dec.risk_level, 3)
        self.assertTrue(triggered, "连续多帧分心应触发预警")
        self.assertEqual(len(engine.events), 1)

        # 刚恢复 2 帧安全驾驶时，由于迟滞机制（异常占比仍在 0.8 -> 0.7 > clear_ratio=0.3），预警不会立刻闪烁关闭
        dec_mid = engine.update(safe_p, timestamp=2002.2)
        self.assertTrue(dec_mid.is_warning)

        # 持续恢复安全驾驶直至异常帧占比低于 clear_ratio，预警平滑解除
        for j in range(10):
            dec = engine.update(safe_p, timestamp=2002.5 + j * 0.2)
        self.assertFalse(dec.is_warning, "持续恢复安全驾驶后应自动解除警报")

    def test_duration_risk_escalation_and_csv_export(self) -> None:
        engine = SlidingWindowWarningEngine(
            SlidingWindowConfig(window_size=8, min_frames=5, trigger_ratio=0.6, escalate_seconds=2.5)
        )
        drink_p = self._make_probs(6, 0.86)  # c6: 饮水 base_risk_level=1

        first_warn_level = None
        escalated_level = None
        for i in range(15):
            dec = engine.update(drink_p, timestamp=3000.0 + i * 0.3)
            if dec.is_warning and first_warn_level is None:
                first_warn_level = dec.risk_level
            if dec.is_warning:
                escalated_level = dec.risk_level

        self.assertEqual(first_warn_level, 1)
        self.assertEqual(escalated_level, 2, "持续分心超过阈值秒数后应自动升级风险等级")

        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "events.csv"
            count = engine.export_events_csv(out_csv)
            self.assertEqual(count, 1)
            self.assertTrue(out_csv.exists())


if __name__ == "__main__":
    unittest.main()
