"""双目超分辨率数据读取模块。"""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset, random_split


IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(folder: Path) -> List[Path]:
    """按文件名排序读取图像路径，保证左右视图一一对应。"""
    if not folder.exists():
        raise FileNotFoundError(f"找不到数据目录：{folder}")
    files = [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS]
    files.sort(key=lambda p: p.name)
    if not files:
        raise FileNotFoundError(f"目录中没有图像文件：{folder}")
    return files


def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """将 PIL 图像转换为 [0, 1] 范围的 CHW Tensor。"""
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _resize_bicubic(image: Image.Image, size: Tuple[int, int]) -> Image.Image:
    """使用双三次插值缩放图像。"""
    return image.resize(size, Image.Resampling.BICUBIC)


def _center_crop_pair(
    left: Image.Image, right: Image.Image, crop_size: int
) -> Tuple[Image.Image, Image.Image]:
    """对左右图进行相同位置的中心裁剪。"""
    width, height = left.size
    crop_size = min(crop_size, width, height)
    left_x = (width - crop_size) // 2
    top = (height - crop_size) // 2
    box = (left_x, top, left_x + crop_size, top + crop_size)
    return left.crop(box), right.crop(box)


def _random_crop_pair(
    left: Image.Image, right: Image.Image, crop_size: int
) -> Tuple[Image.Image, Image.Image]:
    """对左右图进行相同位置的随机裁剪。"""
    width, height = left.size
    crop_size = min(crop_size, width, height)
    if width == crop_size:
        left_x = 0
    else:
        left_x = torch.randint(0, width - crop_size + 1, (1,)).item()
    if height == crop_size:
        top = 0
    else:
        top = torch.randint(0, height - crop_size + 1, (1,)).item()
    box = (left_x, top, left_x + crop_size, top + crop_size)
    return left.crop(box), right.crop(box)


def _augment_pair(
    left: Image.Image, right: Image.Image
) -> Tuple[Image.Image, Image.Image]:
    """同步增强左右图，避免破坏双目几何关系。"""
    if torch.rand(1).item() < 0.5:
        left = left.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        right = right.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if torch.rand(1).item() < 0.5:
        left = left.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        right = right.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return left, right


def _trim_to_scale_multiple(
    left: Image.Image, right: Image.Image, scale: int
) -> Tuple[Image.Image, Image.Image]:
    """裁掉边缘少量像素，确保 HR 尺寸可以被放大倍数整除。"""
    width, height = left.size
    width = max(scale, (width // scale) * scale)
    height = max(scale, (height // scale) * scale)
    return left.crop((0, 0, width, height)), right.crop((0, 0, width, height))


class StereoTrainDataset(Dataset):
    """训练/验证数据集：从 HR 左右图动态生成 LR 左右图。"""

    def __init__(
        self,
        root: str = "data/train",
        scale: int = 2,
        patch_size: int = 64,
        augment: bool = True,
    ) -> None:
        self.root = Path(root)
        self.scale = scale
        self.patch_size = patch_size
        self.augment = augment
        self.left_paths = _list_images(self.root / "HR" / "L")
        self.right_paths = _list_images(self.root / "HR" / "R")
        if len(self.left_paths) != len(self.right_paths):
            raise ValueError("左右 HR 图像数量不一致，请检查 data 目录。")

    def __len__(self) -> int:
        return len(self.left_paths)

    def __getitem__(self, index: int):
        left_hr = Image.open(self.left_paths[index]).convert("RGB")
        right_hr = Image.open(self.right_paths[index]).convert("RGB")

        if left_hr.size != right_hr.size:
            right_hr = _resize_bicubic(right_hr, left_hr.size)

        hr_patch_size = self.patch_size * self.scale
        if self.augment:
            left_hr, right_hr = _random_crop_pair(left_hr, right_hr, hr_patch_size)
            left_hr, right_hr = _augment_pair(left_hr, right_hr)
        else:
            left_hr, right_hr = _center_crop_pair(left_hr, right_hr, hr_patch_size)
        left_hr, right_hr = _trim_to_scale_multiple(left_hr, right_hr, self.scale)

        lr_size = (left_hr.size[0] // self.scale, left_hr.size[1] // self.scale)
        left_lr = _resize_bicubic(left_hr, lr_size)
        right_lr = _resize_bicubic(right_hr, lr_size)

        return {
            "lr_left": _pil_to_tensor(left_lr),
            "lr_right": _pil_to_tensor(right_lr),
            "hr_left": _pil_to_tensor(left_hr),
            "name": self.left_paths[index].stem,
        }


class StereoTestDataset(Dataset):
    """测试数据集：读取 LR 左右图，若存在 HR 左图则同时返回标签。"""

    def __init__(self, root: str = "data/test") -> None:
        self.root = Path(root)
        self.left_lr_paths = _list_images(self.root / "LR" / "L")
        self.right_lr_paths = _list_images(self.root / "LR" / "R")
        if len(self.left_lr_paths) != len(self.right_lr_paths):
            raise ValueError("左右 LR 图像数量不一致，请检查 data/test 目录。")

        hr_left_folder = self.root / "HR" / "L"
        self.hr_left_paths: Optional[List[Path]]
        if hr_left_folder.exists():
            self.hr_left_paths = _list_images(hr_left_folder)
            if len(self.hr_left_paths) != len(self.left_lr_paths):
                raise ValueError("测试 LR 图像和 HR 标签数量不一致。")
        else:
            self.hr_left_paths = None

    def __len__(self) -> int:
        return len(self.left_lr_paths)

    def __getitem__(self, index: int):
        left_lr = Image.open(self.left_lr_paths[index]).convert("RGB")
        right_lr = Image.open(self.right_lr_paths[index]).convert("RGB")
        sample = {
            "lr_left": _pil_to_tensor(left_lr),
            "lr_right": _pil_to_tensor(right_lr),
            "name": self.left_lr_paths[index].stem,
        }
        if self.hr_left_paths is not None:
            hr_left = Image.open(self.hr_left_paths[index]).convert("RGB")
            sample["hr_left"] = _pil_to_tensor(hr_left)
        return sample


def build_train_val_datasets(
    train_root: str,
    val_root: str,
    scale: int,
    patch_size: int,
    val_ratio: float,
    seed: int,
) -> Tuple[Dataset, Dataset]:
    """优先使用独立验证集；否则从训练集中固定随机划分验证集。"""
    val_path = Path(val_root)
    if (val_path / "HR" / "L").exists() and (val_path / "HR" / "R").exists():
        train_dataset = StereoTrainDataset(train_root, scale, patch_size, augment=True)
        val_dataset = StereoTrainDataset(val_root, scale, patch_size, augment=False)
        return train_dataset, val_dataset

    full_dataset = StereoTrainDataset(train_root, scale, patch_size, augment=True)
    val_len = max(1, int(len(full_dataset) * val_ratio))
    train_len = len(full_dataset) - val_len
    if train_len <= 0:
        raise ValueError("训练图像数量太少，无法划分训练集和验证集。")
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(full_dataset, [train_len, val_len], generator)

    val_base = StereoTrainDataset(train_root, scale, patch_size, augment=False)
    val_dataset = Subset(val_base, val_subset.indices)
    return train_subset, val_dataset


def seed_worker(worker_id: int) -> None:
    """DataLoader 多进程下保持 numpy 随机数可复现。"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
