"""双目超分辨率训练入口。"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data_loader import build_train_val_datasets, seed_worker
from model import StereoSRNet
from utils import (
    AverageMeter,
    calculate_psnr,
    calculate_ssim,
    count_parameters,
    crop_to_match,
    ensure_dir,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练双目图像超分辨率模型")
    parser.add_argument("--train-root", default="data/train", help="训练集根目录")
    parser.add_argument("--val-root", default="data/val", help="验证集根目录")
    parser.add_argument("--scale", type=int, default=2, help="超分辨率放大倍数")
    parser.add_argument("--patch-size", type=int, default=64, help="LR 裁剪块大小")
    parser.add_argument("--batch-size", type=int, default=4, help="批大小")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--lr", type=float, default=2e-4, help="学习率")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader 进程数")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="无独立验证集时的划分比例")
    parser.add_argument("--seed", type=int, default=3407, help="随机种子")
    parser.add_argument("--channels", type=int, default=48, help="模型通道数")
    parser.add_argument("--num-blocks", type=int, default=6, help="残差块数量")
    parser.add_argument("--max-disp", type=int, default=24, help="LR 空间最大视差搜索范围")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="模型保存目录")
    parser.add_argument("--log-dir", default="runs/stereo_sr", help="TensorBoard 日志目录")
    return parser.parse_args()


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device, scale: int):
    """在验证集上计算平均 PSNR 和 SSIM。"""
    model.eval()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    for batch in loader:
        lr_left = batch["lr_left"].to(device)
        lr_right = batch["lr_right"].to(device)
        hr_left = batch["hr_left"].to(device)
        sr = model(lr_left, lr_right)
        sr, hr_left = crop_to_match(sr, hr_left)
        psnr_meter.update(calculate_psnr(sr, hr_left, shave=scale), lr_left.size(0))
        ssim_meter.update(calculate_ssim(sr, hr_left), lr_left.size(0))
    return psnr_meter.avg, ssim_meter.avg


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset, val_dataset = build_train_val_datasets(
        args.train_root,
        args.val_root,
        args.scale,
        args.patch_size,
        args.val_ratio,
        args.seed,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )

    model = StereoSRNet(
        scale=args.scale,
        channels=args.channels,
        num_blocks=args.num_blocks,
        max_disp=args.max_disp,
    ).to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(args.log_dir)
        dummy_left = torch.zeros(1, 3, args.patch_size, args.patch_size, device=device)
        dummy_right = torch.zeros_like(dummy_left)
        writer.add_graph(model, (dummy_left, dummy_right))
    except Exception as exc:
        print(f"TensorBoard 初始化失败，将继续训练：{exc}")

    checkpoint_dir = ensure_dir(args.checkpoint_dir)
    best_path = checkpoint_dir / "best_model.pth"
    best_psnr = -1.0
    print(f"使用设备：{device}")
    print(f"训练样本：{len(train_dataset)}，验证样本：{len(val_dataset)}")
    print(f"可训练参数量：{count_parameters(model):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_meter = AverageMeter()
        for batch in train_loader:
            lr_left = batch["lr_left"].to(device)
            lr_right = batch["lr_right"].to(device)
            hr_left = batch["hr_left"].to(device)

            optimizer.zero_grad(set_to_none=True)
            sr = model(lr_left, lr_right)
            sr, hr_left = crop_to_match(sr, hr_left)
            loss = criterion(sr, hr_left)
            loss.backward()
            optimizer.step()
            loss_meter.update(loss.item(), lr_left.size(0))

        scheduler.step()
        val_psnr, val_ssim = validate(model, val_loader, device, args.scale)
        current_lr = optimizer.param_groups[0]["lr"]

        if writer is not None:
            writer.add_scalar("train/loss", loss_meter.avg, epoch)
            writer.add_scalar("val/psnr", val_psnr, epoch)
            writer.add_scalar("val/ssim", val_ssim, epoch)
            writer.add_scalar("train/lr", current_lr, epoch)

        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] "
            f"Loss: {loss_meter.avg:.6f} "
            f"Val PSNR: {val_psnr:.4f} "
            f"Val SSIM: {val_ssim:.4f} "
            f"LR: {current_lr:.8f}"
        )

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(
                {
                    "epoch": epoch,
                    "best_psnr": best_psnr,
                    "model_state": model.state_dict(),
                    "args": vars(args),
                },
                best_path,
            )
            print(f"已保存最佳模型：{best_path}，PSNR={best_psnr:.4f}")

    if writer is not None:
        writer.close()
    print(f"训练完成，最佳验证 PSNR：{best_psnr:.4f}")


if __name__ == "__main__":
    main()
