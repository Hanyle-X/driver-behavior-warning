"""CBAM (Convolutional Block Attention Module) 通道与空间双重注意力机制实现."""

from __future__ import annotations

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """
    通道注意力模块 (Channel Attention Module, CAM).

    同时利用全局平均池化与全局最大池化聚合空间上下文特征，
    经共享瓶颈 MLP 学习各特征通道的重要性权重（关注“看什么”语义特征）。
    """

    def __init__(self, in_channels: int, reduction: int = 16, min_hidden: int = 8) -> None:
        super().__init__()
        hidden_channels = max(min_hidden, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_logit = self.shared_mlp(self.avg_pool(x))
        max_logit = self.shared_mlp(self.max_pool(x))
        attn = self.sigmoid(avg_logit + max_logit)
        return x * attn


class SpatialAttention(nn.Module):
    """
    空间注意力模块 (Spatial Attention Module, SAM).

    沿通道维拼接平均值池化与最大值池化特征图，利用大感受野卷积提取空间显著区域权重
    （聚焦驾驶员手部、手机、水杯、中控及头部姿态等关键区域，抑制车窗外复杂背景干扰）。
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("SpatialAttention kernel_size 仅支持 3 或 7")
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_map, max_map], dim=1)
        attn = self.sigmoid(self.conv(concat))
        return x * attn


class CBAM(nn.Module):
    """
    串联式通道-空间注意力模块 (CBAM).

    支持通过 use_channel / use_spatial 开关独立控制子模块，便于开展毕业论文消融实验：
    - use_channel=True,  use_spatial=False -> 仅通道注意力 (+CA)
    - use_channel=False, use_spatial=True  -> 仅空间注意力 (+SA)
    - use_channel=True,  use_spatial=True  -> 完整 CBAM 注意力 (+CBAM)
    """

    def __init__(
        self,
        in_channels: int,
        reduction: int = 16,
        kernel_size: int = 7,
        use_channel: bool = True,
        use_spatial: bool = True,
    ) -> None:
        super().__init__()
        self.use_channel = use_channel
        self.use_spatial = use_spatial
        self.ca = ChannelAttention(in_channels, reduction=reduction) if use_channel else nn.Identity()
        self.sa = SpatialAttention(kernel_size=kernel_size) if use_spatial else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ca(x)
        out = self.sa(out)
        return out
