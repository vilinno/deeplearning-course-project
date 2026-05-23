"""下载并整理课程项目所需的双目超分辨率数据。

说明：
1. Middlebury 使用公开直链的小型双目样例作为训练/验证数据。
2. KITTI 2012 使用官方 stereo/flow 数据包作为测试数据来源。
3. Flickr1024 官方 Google Drive 文件体积较大，脚本支持在本地已有 zip 时自动整理。
"""

import argparse
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, Optional, Tuple
from urllib.request import Request, urlopen

from PIL import Image


MIDDLEBURY_URLS = {
    "cones": "https://vision.middlebury.edu/stereo/data/scenes2003/newdata/cones/cones-png-2.zip",
    "teddy": "https://vision.middlebury.edu/stereo/data/scenes2003/newdata/teddy/teddy-png-2.zip",
}
KITTI_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_stereo_flow.zip"


def download_file(url: str, output: Path, chunk_size: int = 1024 * 1024) -> None:
    """断点不续传的简单下载函数，适合公开直链小文件和 KITTI 官方包。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 0:
        print(f"已存在，跳过下载：{output}")
        return
    print(f"开始下载：{url}")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=60) as response, output.open("wb") as file:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            file.write(chunk)
            downloaded += len(chunk)
            if total:
                percent = downloaded * 100 / total
                print(f"\r{output.name}: {percent:6.2f}%", end="")
    print(f"\n下载完成：{output}")


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    """解压 zip 文件，若目标目录已存在则复用。"""
    marker = target_dir / ".extracted"
    if marker.exists():
        print(f"已解压，跳过：{target_dir}")
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"开始解压：{zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target_dir)
    marker.write_text("ok", encoding="utf-8")
    print(f"解压完成：{target_dir}")


def copy_image(src: Path, dst: Path) -> None:
    """复制图像，统一转换为 PNG。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as image:
        image.convert("RGB").save(dst)


def make_lr_from_hr(src: Path, dst: Path, scale: int) -> None:
    """从 HR 图像生成 LR 图像。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as image:
        image = image.convert("RGB")
        width, height = image.size
        lr_size = (max(1, width // scale), max(1, height // scale))
        image.resize(lr_size, Image.Resampling.BICUBIC).save(dst)


def first_existing(paths: Iterable[Path]) -> Optional[Path]:
    """返回第一个存在的路径。"""
    for path in paths:
        if path.exists():
            return path
    return None


def prepare_middlebury(download_dir: Path, data_dir: Path) -> None:
    """整理 Middlebury Cones/Teddy 到训练集目录。"""
    for name, url in MIDDLEBURY_URLS.items():
        zip_path = download_dir / f"{name}-png-2.zip"
        extract_dir = download_dir / f"{name}-png-2"
        download_file(url, zip_path)
        extract_zip(zip_path, extract_dir)

        left = first_existing(extract_dir.rglob("im2.png"))
        right = first_existing(extract_dir.rglob("im6.png"))
        if left is None or right is None:
            raise FileNotFoundError(f"Middlebury {name} 中未找到 im2.png / im6.png")
        copy_image(left, data_dir / "train" / "HR" / "L" / f"middlebury_{name}_L.png")
        copy_image(right, data_dir / "train" / "HR" / "R" / f"middlebury_{name}_R.png")


def prepare_flickr_if_available(download_dir: Path, data_dir: Path, limit: int) -> int:
    """如果本地已有 Flickr1024 zip 或解压目录，则尽量整理其中的左右图。"""
    candidates = [download_dir / "flickr1024", download_dir / "Flickr1024"]
    zip_candidates = list(download_dir.glob("*flickr*1024*.zip")) + list(download_dir.glob("*Flickr*1024*.zip"))
    for zip_path in zip_candidates:
        extract_dir = download_dir / zip_path.stem
        extract_zip(zip_path, extract_dir)
        candidates.append(extract_dir)

    count = 0
    for root in candidates:
        if not root.exists():
            continue
        left_files = sorted(list(root.rglob("*_L.png")) + list(root.rglob("*_left.png")) + list(root.rglob("*left*.png")))
        for left in left_files:
            if count >= limit:
                return count
            stem = left.stem.replace("_L", "").replace("_left", "").replace("left", "")
            right_options = [
                left.with_name(left.name.replace("_L", "_R")),
                left.with_name(left.name.replace("_left", "_right")),
                left.with_name(left.name.replace("left", "right")),
                left.parent.parent / "R" / left.name.replace("_L", "_R"),
                left.parent.parent / "right" / left.name.replace("left", "right"),
            ]
            right = first_existing(right_options)
            if right is None:
                continue
            copy_image(left, data_dir / "train" / "HR" / "L" / f"flickr_{count:04d}_{stem}_L.png")
            copy_image(right, data_dir / "train" / "HR" / "R" / f"flickr_{count:04d}_{stem}_R.png")
            count += 1
    return count


def prepare_kitti(download_dir: Path, data_dir: Path, scale: int, limit: int) -> None:
    """整理 KITTI 2012 到测试集目录，原图作为 HR，双三次下采样作为 LR。"""
    zip_path = download_dir / "data_stereo_flow.zip"
    extract_dir = download_dir / "data_stereo_flow"
    download_file(KITTI_URL, zip_path)
    extract_zip(zip_path, extract_dir)

    training_dir = first_existing(extract_dir.rglob("training"))
    if training_dir is None:
        raise FileNotFoundError("KITTI 包中未找到 training 目录")

    left_dir = first_existing([training_dir / "colored_0", training_dir / "image_0"])
    right_dir = first_existing([training_dir / "colored_1", training_dir / "image_1"])
    if left_dir is None or right_dir is None:
        raise FileNotFoundError("KITTI 包中未找到 colored_0/colored_1 或 image_0/image_1")

    left_files = sorted([p for p in left_dir.iterdir() if p.suffix.lower() == ".png"])[:limit]
    for idx, left in enumerate(left_files):
        right = right_dir / left.name
        if not right.exists():
            continue
        out_name = f"kitti_{idx:04d}.png"
        copy_image(left, data_dir / "test" / "HR" / "L" / out_name)
        make_lr_from_hr(left, data_dir / "test" / "LR" / "L" / out_name, scale)
        make_lr_from_hr(right, data_dir / "test" / "LR" / "R" / out_name, scale)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载并整理双目超分辨率数据")
    parser.add_argument("--download-dir", default="downloads", help="原始下载文件保存目录")
    parser.add_argument("--data-dir", default="data", help="整理后的数据目录")
    parser.add_argument("--scale", type=int, default=2, help="生成 LR 图像的下采样倍数")
    parser.add_argument("--kitti-limit", type=int, default=24, help="整理多少张 KITTI 测试图")
    parser.add_argument("--flickr-limit", type=int, default=64, help="如果已有 Flickr1024，最多整理多少对")
    parser.add_argument("--skip-kitti", action="store_true", help="跳过 KITTI 下载整理")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_dir = Path(args.download_dir)
    data_dir = Path(args.data_dir)
    prepare_middlebury(download_dir, data_dir)
    flickr_count = prepare_flickr_if_available(download_dir, data_dir, args.flickr_limit)
    print(f"已整理 Flickr1024 图像对：{flickr_count}")
    if not args.skip_kitti:
        prepare_kitti(download_dir, data_dir, args.scale, args.kitti_limit)
    print("数据准备完成。")


if __name__ == "__main__":
    main()
