# Phase 1: Deep Learning Basics Before SNN

本文件夹对应 `SNN学习路线.pdf` 第 15.1 节：第一阶段，补齐深度学习基础。

建议用 VS Code、Typora 或其他支持 UTF-8 的编辑器阅读本文件。如果在 Windows 终端里直接 `type` 或 `Get-Content` 看到中文乱码，通常只是终端编码显示问题，不影响脚本运行。

这一阶段的目标是：

- 确认 PyTorch 可以使用 GPU。
- 用 `torchvision` 读取 MNIST 和 CIFAR-10。
- 训练一个 MNIST MLP。
- 训练一个 CIFAR-10 CNN。
- 理解 `train loss`、`train acc`、`test loss`、`test acc`。
- 识别基础过拟合现象，并尝试常见缓解方法。

## 目录约定

假设你已经拿到了整个项目文件夹，结构类似：

```txt
SNN/
  requirements.txt
  data/
  phase1/
    README_phase1.md
    phase1_mnist_data_check.py
    phase1_mnist_mlp.py
    phase1_mnist_mlp_plot.py
    phase1_cifar10_data_check.py
    phase1_cifar10_cnn.py
    phase1_cifar10_cnn_improved.py
```

下面所有命令默认都在项目根目录 `SNN/` 下运行，而不是在 `phase1/` 下运行。

Windows PowerShell:

```powershell
cd <你的项目路径>\SNN
```

Linux/macOS shell:

```bash
cd <你的项目路径>/SNN
```

脚本内部会自动把数据集放到项目根目录下的 `data/` 文件夹中。因此换一台计算机时，只需要保持 `phase1/` 和 `requirements.txt` 位于同一个项目根目录下即可。

## 环境安装

推荐 Python 版本：`Python 3.11`。

Windows PowerShell:

```powershell
conda create -n snn python=3.11 -y
conda activate snn
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux/macOS shell:

```bash
conda create -n snn python=3.11 -y
conda activate snn
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` 当前面向 NVIDIA GPU 环境，使用 PyTorch CUDA 12.6 轮子。安装后运行：

```powershell
python -c "import torch, torchvision; print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('cuda_available', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

如果 `cuda_available` 是 `True`，说明 GPU 可用。如果是 `False`，脚本仍会用 CPU 运行，但训练会慢很多。

本实验曾验证过的环境：

```txt
torch 2.11.0+cu126
torchvision 0.26.0+cu126
cuda_available True
device NVIDIA GeForce RTX 4060 Laptop GPU
```

## 数据集说明

MNIST 会由脚本自动下载，并使用 Google 镜像作为备用源。

CIFAR-10 默认由 `torchvision` 自动下载。如果下载很慢，可以手动下载：

```txt
https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
```

下载后放到：

```txt
SNN/data/cifar-10-python.tar.gz
```

然后重新运行 CIFAR-10 脚本，`torchvision` 会自动检查并解压。

如果 CIFAR-10 解压中断导致 `data/cifar-10-batches-py/` 损坏，可以删除该文件夹后重新运行脚本。不要删除 `cifar-10-python.tar.gz`，这样可以避免重新下载压缩包。

## 运行顺序

### 1. MNIST 数据检查

Windows PowerShell:

```powershell
python .\phase1\phase1_mnist_data_check.py
```

Linux/macOS shell:

```bash
python ./phase1/phase1_mnist_data_check.py
```

预期现象：

- Image shape: `[64, 1, 28, 28]`
- Pixel range: `0.0` 到 `1.0`
- Train size: `60000`
- Test size: `10000`
- 如果 GPU 可用，tensor device 为 `cuda:0`

### 2. MNIST MLP 训练

Windows PowerShell:

```powershell
python .\phase1\phase1_mnist_mlp.py
```

Linux/macOS shell:

```bash
python ./phase1/phase1_mnist_mlp.py
```

这个脚本训练一个简单全连接网络：

```txt
Flatten -> Linear -> ReLU -> Linear -> ReLU -> Linear
```

5 轮训练后，测试准确率通常可以达到 `96%` 以上。

### 3. MNIST MLP 曲线绘制

Windows PowerShell:

```powershell
python .\phase1\phase1_mnist_mlp_plot.py
```

Linux/macOS shell:

```bash
python ./phase1/phase1_mnist_mlp_plot.py
```

曲线图片会保存到：

```txt
SNN/phase1/phase1_mnist_mlp_curves.png
```

### 4. CIFAR-10 数据检查

Windows PowerShell:

```powershell
python .\phase1\phase1_cifar10_data_check.py
```

Linux/macOS shell:

```bash
python ./phase1/phase1_cifar10_data_check.py
```

预期现象：

- Image shape: `[64, 3, 32, 32]`
- Pixel range before normalization: `0.0` 到 `1.0`
- Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- Train size: `50000`
- Test size: `10000`

### 5. 基础 CIFAR-10 CNN

Windows PowerShell:

```powershell
python .\phase1\phase1_cifar10_cnn.py
```

Linux/macOS shell:

```bash
python ./phase1/phase1_cifar10_cnn.py
```

这个脚本训练一个三层卷积块的小 CNN。一次观察到的结果是测试准确率约 `76%`，后期出现过拟合：

```txt
epoch 7 test loss: 0.7424, test acc: 0.7656
epoch 10 test loss: 0.9420, test acc: 0.7606
```

### 6. 改进版 CIFAR-10 CNN

Windows PowerShell:

```powershell
python .\phase1\phase1_cifar10_cnn_improved.py
```

Linux/macOS shell:

```bash
python ./phase1/phase1_cifar10_cnn_improved.py
```

这个版本加入：

- `RandomCrop`
- `RandomHorizontalFlip`
- `BatchNorm`
- `Dropout`
- `AdamW weight_decay`

一次观察到的结果是测试准确率约 `81.7%`。

## 概念检查与解释

### 1. MLP 完整训练循环包含什么？

一个完整监督学习训练循环包括：

1. `model.train()`，进入训练模式。
2. 把 images 和 labels 移动到 CPU/GPU 设备。
3. 前向传播：`logits = model(images)`。
4. 计算损失：`loss = criterion(logits, labels)`。
5. 清空旧梯度：`optimizer.zero_grad()`。
6. 反向传播：`loss.backward()`。
7. 参数更新：`optimizer.step()`。
8. 统计训练 loss 和 accuracy。
9. 使用 `model.eval()` 和 `@torch.no_grad()` 在测试集上评估。

### 2. CNN 为什么通常比 MLP 更适合图像？

MLP 会把图像从 `[C, H, W]` 展平成一维向量，模型结构不再直接保留上下左右的局部关系。

CNN 使用卷积核在图像上滑动，可以提取边缘、角点、纹理、局部形状等局部空间特征。同时，卷积层共享参数，所以同一个特征检测器可以用于图像中的不同位置。对于图像任务，这通常带来更好的准确率、更少参数和更好的泛化能力。

### 3. 基础 CIFAR-10 CNN 为什么会过拟合？

基础 CNN 后期表现为训练集继续变好，但测试集不再变好甚至变差。这说明模型学到了训练集中有用的模式，也开始拟合训练集特有的噪声或不具备普适性的细节。

典型过拟合现象：

- `train loss` 持续下降。
- `train acc` 持续上升。
- `test loss` 停止下降或开始上升。
- `test acc` 停滞或下降。

### 4. 数据增强、BatchNorm、Dropout、weight decay 各自做什么？

数据增强会制造随机裁剪、水平翻转等变化，让模型见到更丰富的训练样本，减少死记硬背。

BatchNorm 会稳定中间特征分布，让优化更平滑，通常能加速训练并改善泛化。

Dropout 在训练时随机关闭部分神经元或通道，迫使网络不要过度依赖少量特征。

Weight decay 会惩罚过大的权重，鼓励模型使用更简单的参数，从而减少过拟合。

### 5. 如何阅读 loss 和 accuracy？

正常学习通常表现为：

- `train loss` 下降。
- `train acc` 上升。
- `test loss` 大体下降。
- `test acc` 大体上升。

过拟合通常表现为：

- `train loss` 继续下降。
- `train acc` 继续上升。
- `test loss` 开始上升。
- `test acc` 不再提升或开始下降。

不要只看单个 epoch 的波动，要看连续几个 epoch 的趋势。

## 备注

MNIST 比 CIFAR-10 简单很多。MNIST 是灰度手写数字，背景简单；CIFAR-10 是彩色自然图像，包含更复杂的纹理、背景、视角变化和类别内部差异。

改进版 CNN 中，测试准确率有时会高于训练准确率。这是因为训练阶段使用了随机增强和 Dropout，训练输入更难；测试阶段关闭 Dropout，并使用干净图像。
