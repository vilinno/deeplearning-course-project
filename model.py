"""双目图像超分辨率模型。"""

from typing import List

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """轻量残差块，用于增强纹理表达。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x) * 0.1


def _shift_right_feature(feature: torch.Tensor, disparity: int) -> torch.Tensor:
    """将右视图特征按视差平移，模拟左图像素在右图中的候选匹配。"""
    if disparity == 0:
        return feature
    shifted = torch.zeros_like(feature)
    shifted[:, :, :, disparity:] = feature[:, :, :, :-disparity]
    return shifted


class ParallaxAttention(nn.Module):
    """行方向视差注意力模块。

    对每个左视图像素，在同一行的有限视差范围内寻找右视图匹配信息。
    """

    def __init__(self, channels: int, max_disp: int = 24) -> None:
        super().__init__()
        self.max_disp = max_disp
        self.query = nn.Conv2d(channels, channels, kernel_size=1)
        self.key = nn.Conv2d(channels, channels, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.query(left), dim=1)
        k = F.normalize(self.key(right), dim=1)
        v = self.value(right)

        scores: List[torch.Tensor] = []
        values: List[torch.Tensor] = []
        max_disp = min(self.max_disp, left.shape[-1] - 1)
        for disparity in range(max_disp + 1):
            shifted_k = _shift_right_feature(k, disparity)
            shifted_v = _shift_right_feature(v, disparity)
            scores.append((q * shifted_k).sum(dim=1, keepdim=True))
            values.append(shifted_v)

        attention = torch.softmax(torch.cat(scores, dim=1), dim=1)
        stacked_values = torch.stack(values, dim=1)
        context = (attention.unsqueeze(2) * stacked_values).sum(dim=1)
        return self.fuse(torch.cat([left, context], dim=1))


class StereoSRNet(nn.Module):
    """轻量级双目超分辨率网络，输出高分辨率左视图。"""

    def __init__(
        self,
        scale: int = 2,
        channels: int = 48,
        num_blocks: int = 6,
        max_disp: int = 24,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.attention = ParallaxAttention(channels, max_disp=max_disp)
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_blocks)])
        self.body_tail = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * scale * scale, kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, kernel_size=3, padding=1),
        )

    def forward(self, left_lr: torch.Tensor, right_lr: torch.Tensor) -> torch.Tensor:
        left_feat = self.head(left_lr)
        right_feat = self.head(right_lr)
        fused = self.attention(left_feat, right_feat)
        body_feat = self.body_tail(self.body(fused)) + fused
        residual = self.upsample(body_feat)
        base = F.interpolate(left_lr, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return residual + base
