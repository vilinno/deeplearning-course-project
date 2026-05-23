"""训练、评估和可视化工具函数。"""

import math
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def set_seed(seed: int = 3407) -> None:
    """设置所有常见随机种子，保证实验尽可能可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> Path:
    """创建目录并返回 Path 对象。"""
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class AverageMeter:
    """记录均值的简单工具。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)


def calculate_psnr(sr: torch.Tensor, hr: torch.Tensor, shave: int = 0) -> float:
    """计算 RGB 图像 PSNR，输入范围应为 [0, 1]。"""
    sr = torch.clamp(sr.detach(), 0.0, 1.0)
    hr = torch.clamp(hr.detach(), 0.0, 1.0)
    if shave > 0:
        sr = sr[..., shave:-shave, shave:-shave]
        hr = hr[..., shave:-shave, shave:-shave]
    mse = F.mse_loss(sr, hr).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def calculate_ssim(sr: torch.Tensor, hr: torch.Tensor) -> float:
    """计算批量 RGB 图像的简化 SSIM。"""
    sr = torch.clamp(sr.detach(), 0.0, 1.0)
    hr = torch.clamp(hr.detach(), 0.0, 1.0)
    channel = sr.shape[1]
    window = _gaussian_window(11, 1.5, channel, sr.device, sr.dtype)

    mu_sr = F.conv2d(sr, window, padding=5, groups=channel)
    mu_hr = F.conv2d(hr, window, padding=5, groups=channel)
    mu_sr_sq = mu_sr.pow(2)
    mu_hr_sq = mu_hr.pow(2)
    mu_sr_hr = mu_sr * mu_hr

    sigma_sr_sq = F.conv2d(sr * sr, window, padding=5, groups=channel) - mu_sr_sq
    sigma_hr_sq = F.conv2d(hr * hr, window, padding=5, groups=channel) - mu_hr_sq
    sigma_sr_hr = F.conv2d(sr * hr, window, padding=5, groups=channel) - mu_sr_hr

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu_sr_hr + c1) * (2 * sigma_sr_hr + c2)) / (
        (mu_sr_sq + mu_hr_sq + c1) * (sigma_sr_sq + sigma_hr_sq + c2)
    )
    return float(ssim_map.mean().item())


def _gaussian_window(
    window_size: int,
    sigma: float,
    channel: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel_2d.expand(channel, 1, window_size, window_size).contiguous()


def count_parameters(model: torch.nn.Module) -> int:
    """统计可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def crop_to_match(sr: torch.Tensor, hr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """当测试图像尺寸有少量差异时，中心裁剪到共同尺寸。"""
    height = min(sr.shape[-2], hr.shape[-2])
    width = min(sr.shape[-1], hr.shape[-1])

    def _crop(x: torch.Tensor) -> torch.Tensor:
        top = (x.shape[-2] - height) // 2
        left = (x.shape[-1] - width) // 2
        return x[..., top : top + height, left : left + width]

    return _crop(sr), _crop(hr)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """将 CHW 或 BCHW Tensor 转为 PIL 图像。"""
    if tensor.dim() == 4:
        tensor = tensor[0]
    array = torch.clamp(tensor.detach().cpu(), 0.0, 1.0).permute(1, 2, 0).numpy()
    array = (array * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def save_comparison_image(
    lr_left: torch.Tensor,
    sr: torch.Tensor,
    hr: Optional[torch.Tensor],
    save_path: str,
    scale: int,
) -> None:
    """保存 LR 上采样、SR、HR 和误差热力图的横向对比图。"""
    lr_up = F.interpolate(lr_left.unsqueeze(0), scale_factor=scale, mode="bicubic", align_corners=False)[0]
    images = [tensor_to_image(lr_up), tensor_to_image(sr)]
    if hr is not None:
        images.append(tensor_to_image(hr))
        error = torch.mean(torch.abs(torch.clamp(sr, 0, 1) - torch.clamp(hr, 0, 1)), dim=0)
        error = error / (error.max() + 1e-8)
        heat = torch.stack([error, torch.zeros_like(error), 1.0 - error], dim=0)
        images.append(tensor_to_image(heat))

    width = sum(img.width for img in images)
    height = max(img.height for img in images)
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    x_offset = 0
    for img in images:
        canvas.paste(img, (x_offset, 0))
        x_offset += img.width
    ensure_dir(str(Path(save_path).parent))
    canvas.save(save_path)
