# Project: Stereo Image Super-Resolution (双目图像超分辨率)

## 1. 项目目标
构建一个深度学习模型，将低分辨率（LR）的立体图像对（左视图、右视图）作为输入，重建出高分辨率（HR）的图像。

创建一份文档，包含对这个项目神经网络原理和参数设置的讲解，给其他不了解这个项目的人讲解为什么这个项目可以实现双目超分辨率重建的任务。

撰写实验报告，实验报告中写清楚网络结构、实现细节（关键超参数设置）、 实验结果，实验结果需要用可视化的形式给出

创建一份教程文档，以这个项目为例，为深度学习的零基础学习人士讲解深度学习的原理和实现方式。

## 2. 任务地址和评价指标

参考以下资料，了解任务详情。

- Vmamba: Visual state space model
- Videomamba: State space model for efficient video understanding
- MambaIR: A simple baseline for image restoration with state-space model
- SwiniPASSR: Swin transformer based parallax attention network for stereo image super- resolution
- Swinfsr: Stereo image super-resolution using swinir and frequency domain knowledge

评价指标： PSNR、SSIM、推理时间（或者参数量）

## 3. 数据准备
- **数据来源**:
  - 训练/验证集：
    - Flickr1024: https://yingqianwang.github.io/Flickr1024/
    - Middlebury: https://vision.middlebury.edu/
  - 测试集：KITTI 2012: https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_completion
- **数据格式**:
  - 训练数据（你需要在数据来源提供的url中获取低分辨率图像）:
    - `data/train/HR/L`: 存放高分辨率左视图，如 `0001_L.png`。
    - `data/train/HR/R`: 存放高分辨率右视图，如 `0001_R.png`。
  - 测试数据:
    - `data/test/LR/L`: 存放低分辨率左视图。
    - `data/test/LR/R`: 存放低分辨率右视图。
    - `data/test/HR/L`: 存放用于对比评估的高分辨率左视图标签。

## 4. 技术栈与环境
- **框架**: PyTorch
- **可视化**: 使用 TensorBoard 记录损失曲线、PSNR指标及模型计算图。
- **其他库**: torchvision, opencv-python, numpy, tensorboard, Pillow。如有遗漏你可以自行补充。

## 5. 关键要求
- **可复现性**: 所有涉及随机操作的代码（random, numpy, torch）必须设置固定种子 `seed=3407`。
- **模块化**: 代码需拆分为 `data_loader.py`, `model.py`, `train.py`, `test.py` 模块。
- **模型保存**: 仅保存在验证集上PSNR最高的模型权重文件。
- **中文书写**：你编写的代码注释、实验报告、讲解文档、教程文档都需要用中文书写。以md文件格式给出。存放在项目根目录的\notes文件夹中。