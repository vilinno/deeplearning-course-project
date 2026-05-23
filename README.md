# 双目图像超分辨率课程项目

本项目使用 PyTorch 实现一个轻量级双目图像超分辨率网络。模型输入低分辨率左、右视图，利用右视图提供的互补纹理信息，重建高分辨率左视图。

## 目录结构

```text
data_loader.py              # 数据读取与 LR 动态生成
model.py                    # 双目超分辨率网络
train.py                    # 训练入口
test.py                     # 测试入口
utils.py                    # 指标、随机种子、可视化工具
notes/                      # 中文报告、原理说明和教程
```

## 数据放置

```text
data/train/HR/L             # 训练高分辨率左视图
data/train/HR/R             # 训练高分辨率右视图
data/test/LR/L              # 测试低分辨率左视图
data/test/LR/R              # 测试低分辨率右视图
data/test/HR/L              # 可选，测试高分辨率左视图标签
```

训练阶段会从 HR 图像动态生成 LR 图像，因此不强制要求训练集提前准备 LR 文件。

自动下载并整理公开数据：

```bash
python prepare_datasets.py
```

脚本会下载 Middlebury Cones/Teddy 作为训练样例，并下载 KITTI 2012 stereo/flow 官方包生成测试 LR/HR。Flickr1024 官方文件较大且来自 Google Drive；如果已将 `flickr1024.zip` 放入 `downloads/`，脚本会尝试自动整理其中的左右图。

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练

```bash
python train.py
```

默认参数为：`seed=3407`、`scale=2`、`patch_size=64`、`batch_size=4`、`epochs=100`、`lr=2e-4`。训练过程中只保存验证集 PSNR 最高的模型到 `checkpoints/best_model.pth`。

查看 TensorBoard：

```bash
tensorboard --logdir runs
```

## 测试

```bash
python test.py --checkpoint checkpoints/best_model.pth
```

测试脚本会输出 PSNR、SSIM、平均推理时间、参数量，并将对比图保存到 `notes/实验结果可视化/`。
