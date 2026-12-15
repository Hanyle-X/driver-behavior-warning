"""Grad-CAM 类激活热力图可视化模块（用于直观验证 CBAM 注意力机制对关键区域的聚焦效果）."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """轻量级 Grad-CAM 提取器，兼容 ResNet18、MobileNetV3 与 MobileNetV3+CBAM."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module: nn.Module, inputs: Tuple, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self, module: nn.Module, grad_input: Tuple, grad_output: Tuple[torch.Tensor, ...]
    ) -> None:
        self._gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """
        计算单张输入图像的 Grad-CAM 归一化热力图.

        Args:
            input_tensor: 形状为 [1, 3, H, W] 的标准化图像张量
            target_class: 目标类别索引；若为 None 则默认取模型预测概率最高类别

        Returns:
            cam_map: [H, W] 范围在 [0, 1] 的浮点热力图
            pred_idx: 预测类别索引
            probs: [num_classes] 预测概率向量
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            x = input_tensor.requires_grad_(True)
            logits = self.model(x)
            probs_tensor = torch.softmax(logits, dim=1)
            pred_idx = int(torch.argmax(probs_tensor, dim=1).item())
            cls_idx = pred_idx if target_class is None else int(target_class)

            score = logits[0, cls_idx]
            score.backward()

        probs = probs_tensor[0].detach().cpu().numpy()
        if self._activations is None or self._gradients is None:
            h, w = input_tensor.shape[-2], input_tensor.shape[-1]
            return np.zeros((h, w), dtype=np.float32), pred_idx, probs

        # 全局平均梯度权重 alpha_k = mean_{i,j}(dY^c / dA^k_{i,j})
        weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self._activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[-2], input_tensor.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-7:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np.astype(np.float32), pred_idx, probs

    @staticmethod
    def overlay_on_bgr(bgr_img: np.ndarray, cam_map: np.ndarray, alpha: float = 0.42) -> np.ndarray:
        """将 [0, 1] 热力图缩放并叠加至原始 BGR 图像上."""
        h, w = bgr_img.shape[:2]
        resized_cam = cv2.resize(cam_map, (w, h))
        heatmap_u8 = np.uint8(255 * np.clip(resized_cam, 0.0, 1.0))
        heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        blended = cv2.addWeighted(bgr_img, 1.0 - alpha, heatmap_bgr, alpha, 0)
        return blended

    def close(self) -> None:
        """释放 Hook 句柄，防止内存泄漏."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()
