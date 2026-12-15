# 基于深度学习的驾驶员异常行为分析与预警系统

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hanyle-X/driver-behavior-warning/blob/main/notebooks/train_colab.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)
![PyQt6](https://img.shields.io/badge/GUI-PyQt6%20%2B%20OpenCV-16a34a)

本科毕业设计工程仓库：**《基于深度学习的驾驶员异常行为分析与预警》**。  
系统完整覆盖 **“数据集防泄漏划分 → 轻量化模型与 CBAM 注意力改进 → 基准对比与消融实验 → Grad-CAM 可解释性分析 → 滑动窗口多帧联合预警 → OpenCV + PyQt6 桌面监测软件”** 全流程，支持 **Google Colab 云端一键训练 + 本地桌面端实时推理**。

---

## 一、 核心技术方案

| 模块 | 方案设计 | 关键细节与学术规范 |
| :--- | :--- | :--- |
| **数据集** | State Farm Distracted Driver Detection | 10 类驾驶行为（`c0`~`c9`）；依据 `driver_imgs_list.csv` 按**驾驶员 ID (`subject`) 分组分层划分**，训练/验证驾驶员零交集，杜绝连续相似帧数据泄漏；**禁用随机水平翻转**以保护左右手行为（`c1/c3`、`c2/c4`）语义标签 |
| **基准模型** | `ResNet18` | 标准残差卷积基准网络，用于对比参数量、推理帧率与分类精度 |
| **主力模型** | `MobileNetV3-Large` | 基于倒残差与 h-swish 的轻量化视觉主干，兼顾边缘/桌面端实时推理 |
| **核心创新点** | 引入 **CBAM** 双重注意力机制 | 在 MobileNetV3 多尺度语义阶段（`28×28`、`14×14`、`7×7`）嵌入通道注意力（CA）与空间注意力（SA），聚焦手部、手机、水杯及头部姿态区域，抑制车窗外复杂背景干扰；支持 `+CA`、`+SA`、`+CBAM` 完整消融实验与 **Grad-CAM 热力图**可视化 |
| **预警机制** | **滑动窗口 + 双阈值迟滞多帧联合判断** | 融合长度为 $N$ 的时序衰减加权概率平滑与窗口异常帧投票占比 $r_{\text{abn}}$，采用触发阈值 $\tau_{\text{on}}$ 与解除阈值 $\tau_{\text{off}}$ 迟滞状态机及持续时长风险升级（1~3 级），大幅降低单帧跳变误报与临界警报闪烁 |
| **软件系统** | `PyTorch` + `OpenCV` + `PyQt6` | 支持摄像头实时监测、视频文件检测、单图测试、实时 10 类概率分布、滑动窗口阈值在线调节、Grad-CAM 实时叠加及预警事件 CSV 导出 |

---

## 二、 State Farm 10 类驾驶行为与初始风险分级

| 类别编码 | 英文标签 | 中文名称 | 是否异常 | 基础预警等级 |
| :---: | :--- | :--- | :---: | :---: |
| `c0` | Safe driving | 安全驾驶 | 否 | 正常驾驶 (0级) |
| `c1` | Texting - right | 右手发短信/打字 | 是 | 三级警报 (高危) |
| `c2` | Talking on the phone - right | 右手接打电话 | 是 | 二级预警 (中危) |
| `c3` | Texting - left | 左手发短信/打字 | 是 | 三级警报 (高危) |
| `c4` | Talking on the phone - left | 左手接打电话 | 是 | 二级预警 (中危) |
| `c5` | Operating the radio | 操作中控/收音机 | 是 | 二级预警 (中危) |
| `c6` | Drinking | 饮水/喝饮料 | 是 | 一级提示 (低危，持续超时自动升级) |
| `c7` | Reaching behind | 转身向后拿取物品 | 是 | 三级警报 (高危) |
| `c8` | Hair and makeup | 整理仪容/化妆 | 是 | 二级预警 (中危) |
| `c9` | Talking to passenger | 转头与乘客交谈 | 是 | 二级预警 (中危) |

---

## 三、 项目目录结构

```text
driver-behavior-warning/
├── configs/
│   └── default.yaml              # 数据集、训练超参数与滑动窗口预警默认配置
├── notebooks/
│   └── train_colab.ipynb         # Google Colab 云端一键训练与消融实验笔记本
├── src/
│   ├── config.py                 # 10 类行为定义、风险等级映射与 YAML 加载
│   ├── data/
│   │   ├── split_by_driver.py    # 按驾驶员 ID 分组分层划分算法（防数据泄漏）
│   │   └── dataset.py            # PyTorch Dataset 与驾驶舱专用数据增强
│   ├── models/
│   │   ├── cbam.py               # ChannelAttention / SpatialAttention / CBAM 模块
│   │   └── factory.py            # ResNet18、MobileNetV3 及多阶段 CBAM 模型工厂
│   ├── engine/
│   │   ├── trainer.py            # AMP 混合精度 + Cosine 预热训练主循环
│   │   └── evaluator.py          # 混淆矩阵、分类报告与推理 FPS 基准测速
│   ├── utils/
│   │   ├── gradcam.py            # Grad-CAM 注意力热力图提取与叠加
│   │   ├── plots.py              # Loss/Acc 收敛曲线、混淆矩阵与消融对比绘图
│   │   └── seed.py               # 随机种子固定与 CUDA / MPS / CPU 自动选择
│   ├── warning/
│   │   └── sliding_window.py     # 滑动窗口 + 双阈值迟滞多帧联合预警状态机
│   └── ui/
│       ├── worker.py             # QThread 视频推理线程与原生中文 HUD 绘制
│       └── main_window.py        # PyQt6 智能座舱监测与预警桌面主界面
├── scripts/
│   ├── prepare_split.py          # 按驾驶员 ID 划分数据命令行工具
│   ├── export_onnx.py            # PyTorch .pth 转 ONNX 部署模型脚本
│   └── demo_video_infer.py       # 离线视频滑动窗口预警叠加渲染脚本
├── train.py                      # 单模型训练入口
├── evaluate.py                   # 独立验证评估与 Grad-CAM 导出入口
├── run_ablation.py               # 基准对比实验 + CBAM 消融实验一键运行入口
├── app.py                        # PyQt6 桌面预警软件启动入口
└── tests/
    └── test_core_logic.py        # 核心划分逻辑、滑动窗口预警及代码编译单元测试
```

---

## 四、 Google Colab 云端训练指南（推荐）

1. 点击本页顶部的 **Open in Colab** 徽章（或在 [Google Colab](https://colab.research.google.com/) 中选择 **文件 → 打开笔记本 → GitHub**，输入 `Hanyle-X/driver-behavior-warning` 打开 `notebooks/train_colab.ipynb`）。
2. 在 Colab 右上角 **更改运行时类型** 中选择 **L4 GPU** 或 **T4 GPU**。
3. 按顺序运行单元格即可自动完成：
   - 挂载 Google Drive 并从 GitHub 拉取最新代码；
   - 从 Google Drive 或通过 Kaggle `kaggle.json` 高速解压 State Farm 训练集；
   - 按驾驶员 ID 划分训练集与验证集；
   - 运行单模型训练或 **一键运行 5 组基准对比与 CBAM 消融实验**（`resnet18`、`mobilenet_v3_large`、`+CA`、`+SA`、`+CBAM`）；
   - 自动将最佳权重 `best.pth`、收敛曲线、混淆矩阵、Grad-CAM 热力图及可直接复制到论文里的 Markdown 实验汇总表 `ablation_summary.md` 保存到你的 Google Drive。

---

## 五、 本地环境安装与 PyQt6 预警软件运行

将云端训练好的 `best.pth` 下载到本地（例如放到 `weights/best.pth` 或 `outputs/mobilenet_v3_large_cbam/best.pth`），在本地电脑执行：

```bash
# 1. 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate   # Windows 使用: .venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动 PyQt6 驾驶员异常行为实时预警系统
python app.py --checkpoint weights/best.pth
```

> **提示**：即使还未下载云端训练权重，也可以直接运行 `python app.py`，点击界面右侧的 **「体验演示模型」** 按钮预览界面、摄像头实时流、Grad-CAM 热力图与滑动窗口参数调节效果。

### 常用命令行脚本

```bash
# 1. 按驾驶员 ID 划分数据集
python scripts/prepare_split.py --csv-path data/state_farm/driver_imgs_list.csv --output-dir data/splits

# 2. 本地或服务器训练改进模型 MobileNetV3-Large + CBAM
python train.py --model mobilenet_v3_large_cbam --epochs 25 --batch-size 64

# 3. 一键运行完整基准对比 + CBAM 消融实验
python run_ablation.py --epochs 25 --batch-size 64

# 4. 评估权重并导出 Grad-CAM 热力图对比样例
python evaluate.py --checkpoint outputs/mobilenet_v3_large_cbam/best.pth --gradcam-samples 10

# 5. 导出 ONNX 轻量化模型
python scripts/export_onnx.py --checkpoint outputs/mobilenet_v3_large_cbam/best.pth
```
