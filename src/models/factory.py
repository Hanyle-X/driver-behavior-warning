"""模型构建工厂：支持 ResNet18、MobileNetV3 及多阶段 CBAM 融合与消融变体."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision import models

from src.config import CLASS_CODES, NUM_CLASSES
from src.models.cbam import CBAM

SUPPORTED_MODELS: Tuple[str, ...] = (
    "resnet18",
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "mobilenet_v3_large_ca",
    "mobilenet_v3_large_sa",
    "mobilenet_v3_large_cbam",
    "mobilenet_v3_small_cbam",
)


class MobileNetV3WithAttention(nn.Module):
    """
    在 MobileNetV3 多尺度语义阶段嵌入 CBAM 注意力机制的轻量化分类网络.

    设计要点：
    1. 完整保留 torchvision 预训练 MobileNetV3 的 features 主干参数，无需破坏 ImageNet 预训练权重；
    2. 自动探测主干特征图的下采样阶段边界，在中高层语义阶段（28x28、14x14 及末端 7x7 特征层）
       嵌入轻量级 CBAM 模块，在几乎不增加计算开销的前提下强化手部与局部小物体特征表达。
    """

    def __init__(
        self,
        variant: str = "large",
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.3,
        use_channel: bool = True,
        use_spatial: bool = True,
        reduction: int = 16,
    ) -> None:
        super().__init__()
        if variant == "large":
            weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
            base = models.mobilenet_v3_large(weights=weights)
        elif variant == "small":
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.mobilenet_v3_small(weights=weights)
        else:
            raise ValueError(f"未知的 MobileNetV3 变体: {variant}")

        self.features = base.features
        self.avgpool = base.avgpool

        # 动态探测各层输出尺寸，自动定位 28x28、14x14 阶段末端以及最终特征输出层
        stage_indices, stage_channels = self._probe_attention_positions()
        self.stage_attentions = nn.ModuleDict(
            {
                str(idx): CBAM(
                    in_channels=ch,
                    reduction=reduction,
                    kernel_size=7,
                    use_channel=use_channel,
                    use_spatial=use_spatial,
                )
                for idx, ch in zip(stage_indices, stage_channels)
            }
        )
        self.last_attn_key = str(stage_indices[-1])

        # 替换分类头 Dropout 与输出类别数
        in_features_cls = base.classifier[0].in_features
        hidden_features_cls = base.classifier[0].out_features
        self.classifier = nn.Sequential(
            base.classifier[0],
            base.classifier[1],
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(hidden_features_cls, num_classes),
        )
        self._in_features_cls = in_features_cls

    def _probe_attention_positions(self) -> Tuple[List[int], List[int]]:
        shapes: List[Tuple[int, int]] = []
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            for layer in self.features:
                x = layer(x)
                shapes.append((x.shape[1], x.shape[2]))  # (channels, spatial_h)

        selected_indices: List[int] = []
        # 选择分辨率为 28 和 14 阶段的最后一层（下采样前）+ 末端高层语义层
        for idx in range(len(shapes) - 1):
            curr_h = shapes[idx][1]
            next_h = shapes[idx + 1][1]
            if curr_h in (28, 14) and next_h < curr_h:
                selected_indices.append(idx)
        last_idx = len(shapes) - 1
        if last_idx not in selected_indices:
            selected_indices.append(last_idx)

        selected_channels = [shapes[i][0] for i in selected_indices]
        return selected_indices, selected_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx, layer in enumerate(self.features):
            x = layer(x)
            key = str(idx)
            if key in self.stage_attentions:
                x = self.stage_attentions[key](x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def create_model(
    model_name: str = "mobilenet_v3_large_cbam",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """按名称构建模型（支持基准对比实验与注意力消融实验）."""
    name = model_name.lower().strip()
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"不支持的模型: {name}，可选列表: {SUPPORTED_MODELS}")

    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        hidden_dim = model.classifier[0].out_features
        model.classifier = nn.Sequential(
            model.classifier[0],
            model.classifier[1],
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )
        return model

    if name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        hidden_dim = model.classifier[0].out_features
        model.classifier = nn.Sequential(
            model.classifier[0],
            model.classifier[1],
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )
        return model

    if name == "mobilenet_v3_large_ca":
        return MobileNetV3WithAttention(
            variant="large",
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            use_channel=True,
            use_spatial=False,
        )

    if name == "mobilenet_v3_large_sa":
        return MobileNetV3WithAttention(
            variant="large",
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            use_channel=False,
            use_spatial=True,
        )

    if name == "mobilenet_v3_large_cbam":
        return MobileNetV3WithAttention(
            variant="large",
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            use_channel=True,
            use_spatial=True,
        )

    if name == "mobilenet_v3_small_cbam":
        return MobileNetV3WithAttention(
            variant="small",
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            use_channel=True,
            use_spatial=True,
        )

    raise ValueError(f"未处理的模型分支: {name}")


def count_parameters(model: nn.Module) -> Dict[str, float]:
    """统计模型总参数量与可训练参数量（单位：Million）."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "total_params_m": round(total / 1e6, 4),
        "trainable_params_m": round(trainable / 1e6, 4),
    }


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """自动获取用于 Grad-CAM 热力图可视化的末端卷积/注意力特征层."""
    if isinstance(model, MobileNetV3WithAttention):
        return model.stage_attentions[model.last_attn_key]
    if hasattr(model, "features") and isinstance(model.features, nn.Sequential):
        return model.features[-1]
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    raise ValueError(f"无法自动识别模型 {type(model).__name__} 的 Grad-CAM 目标层")


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
    fallback_model_name: str = "mobilenet_v3_large_cbam",
) -> Tuple[nn.Module, Dict[str, object]]:
    """
    从训练保存的 .pth 权重文件中自动恢复对应模型结构与元数据.

    云端 Colab 训练保存的权重自带 model_name / img_size / class_codes 等元信息，
    本地 PyQt6 桌面端加载时无需手动指定结构即可零误差对齐。
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到权重文件: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model_name = str(ckpt.get("model_name", fallback_model_name))
        num_classes = int(ckpt.get("num_classes", NUM_CLASSES))
        dropout = float(ckpt.get("dropout", 0.3))
        state_dict = ckpt["state_dict"]
        meta = {
            "model_name": model_name,
            "num_classes": num_classes,
            "img_size": int(ckpt.get("img_size", 224)),
            "best_val_acc": ckpt.get("best_val_acc", None),
            "epoch": ckpt.get("epoch", None),
            "class_codes": ckpt.get("class_codes", CLASS_CODES),
        }
    else:
        model_name = fallback_model_name
        state_dict = ckpt
        meta = {
            "model_name": model_name,
            "num_classes": NUM_CLASSES,
            "img_size": 224,
            "class_codes": CLASS_CODES,
        }

    model = create_model(
        model_name=model_name,
        num_classes=int(meta["num_classes"]),
        pretrained=False,
        dropout=dropout if isinstance(ckpt, dict) and "state_dict" in ckpt else 0.3,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, meta
