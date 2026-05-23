"""双目超分辨率测试入口。"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_loader import StereoTestDataset
from model import StereoSRNet
from utils import (
    AverageMeter,
    calculate_psnr,
    calculate_ssim,
    count_parameters,
    crop_to_match,
    ensure_dir,
    save_comparison_image,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试双目图像超分辨率模型")
    parser.add_argument("--test-root", default="data/test", help="测试集根目录")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth", help="模型权重路径")
    parser.add_argument("--scale", type=int, default=2, help="超分辨率放大倍数")
    parser.add_argument("--channels", type=int, default=48, help="模型通道数")
    parser.add_argument("--num-blocks", type=int, default=6, help="残差块数量")
    parser.add_argument("--max-disp", type=int, default=24, help="LR 空间最大视差搜索范围")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 进程数")
    parser.add_argument("--seed", type=int, default=3407, help="随机种子")
    parser.add_argument("--save-dir", default="notes/实验结果可视化", help="可视化结果保存目录")
    parser.add_argument("--max-visuals", type=int, default=12, help="最多保存多少张对比图")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到模型权重：{checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    saved_args = checkpoint.get("args", {})
    scale = int(saved_args.get("scale", args.scale))
    channels = int(saved_args.get("channels", args.channels))
    num_blocks = int(saved_args.get("num_blocks", args.num_blocks))
    max_disp = int(saved_args.get("max_disp", args.max_disp))

    model = StereoSRNet(scale=scale, channels=channels, num_blocks=num_blocks, max_disp=max_disp).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dataset = StereoTestDataset(args.test_root)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    save_dir = ensure_dir(args.save_dir)

    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    time_meter = AverageMeter()
    has_hr = "hr_left" in dataset[0]

    print(f"使用设备：{device}")
    print(f"测试样本：{len(dataset)}")
    print(f"可训练参数量：{count_parameters(model):,}")

    with torch.no_grad():
        for index, batch in enumerate(loader):
            lr_left = batch["lr_left"].to(device)
            lr_right = batch["lr_right"].to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            sr = model(lr_left, lr_right)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            time_meter.update(elapsed)

            hr_left = batch.get("hr_left")
            if hr_left is not None:
                hr_left = hr_left.to(device)
                sr, hr_left = crop_to_match(sr, hr_left)
                psnr_meter.update(calculate_psnr(sr, hr_left, shave=scale))
                ssim_meter.update(calculate_ssim(sr, hr_left))

            name = batch["name"][0]
            if index < args.max_visuals:
                save_comparison_image(
                    lr_left[0].cpu(),
                    sr[0].cpu(),
                    hr_left[0].cpu() if hr_left is not None else None,
                    str(save_dir / f"{name}_compare.png"),
                    scale,
                )

    if has_hr:
        print(f"平均 PSNR：{psnr_meter.avg:.4f} dB")
        print(f"平均 SSIM：{ssim_meter.avg:.4f}")
    else:
        print("测试集中未找到 HR 左视图标签，仅保存超分辨率可视化结果。")
    print(f"平均推理时间：{time_meter.avg * 1000:.2f} ms/张")
    print(f"可视化结果目录：{save_dir}")


if __name__ == "__main__":
    main()
