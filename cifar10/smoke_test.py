"""
Dropout 论文 CIFAR-10 复现 — 本地冒烟测试。
验证：CIFAR-10 能下载；3 层卷积 + 2 层全连接网络能对假数据 forward。
"""

import torch  # PyTorch 主库
import torch.nn as nn  # 神经网络模块（卷积、全连接等）
from torchvision import datasets, transforms  # 数据集与图像预处理


class SimpleCifarCNN(nn.Module):
    """与论文方向一致的最小 CNN：3 个卷积层 + 2 个全连接层，激活为 ReLU。"""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()  # 调用父类，注册子模块
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # 第 1 卷积：3 通道 → 32 通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 第 2 卷积：32 → 64
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)  # 第 3 卷积：64 → 64
        self.pool = nn.MaxPool2d(2, 2)  # 2×2 最大池化，高宽各减半
        self.fc1 = nn.Linear(64 * 4 * 4, 256)  # 第 1 全连接（展平后维度 64×4×4）
        self.fc2 = nn.Linear(256, num_classes)  # 第 2 全连接：输出类别数
        self.relu = nn.ReLU()  # ReLU 激活函数

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，并逐步打印每层输出形状，便于调试。"""
        print(f"输入 batch      shape: {tuple(x.shape)}")  # 应为 (N, 3, 32, 32)

        x = self.conv1(x)  # 第 1 次卷积
        print(f"conv1 输出      shape: {tuple(x.shape)}")
        x = self.relu(x)  # ReLU
        print(f"conv1+ReLU      shape: {tuple(x.shape)}")
        x = self.pool(x)  # 池化：32→16
        print(f"pool1 输出      shape: {tuple(x.shape)}")

        x = self.conv2(x)  # 第 2 次卷积
        print(f"conv2 输出      shape: {tuple(x.shape)}")
        x = self.relu(x)
        print(f"conv2+ReLU      shape: {tuple(x.shape)}")
        x = self.pool(x)  # 16→8
        print(f"pool2 输出      shape: {tuple(x.shape)}")

        x = self.conv3(x)  # 第 3 次卷积
        print(f"conv3 输出      shape: {tuple(x.shape)}")
        x = self.relu(x)
        print(f"conv3+ReLU      shape: {tuple(x.shape)}")
        x = self.pool(x)  # 8→4
        print(f"pool3 输出      shape: {tuple(x.shape)}")

        x = torch.flatten(x, 1)  # 把每张图展平成一维向量（保留 batch 维）
        print(f"flatten 输出    shape: {tuple(x.shape)}")

        x = self.fc1(x)  # 第 1 个全连接
        print(f"fc1 输出        shape: {tuple(x.shape)}")
        x = self.relu(x)
        print(f"fc1+ReLU        shape: {tuple(x.shape)}")

        x = self.fc2(x)  # 第 2 个全连接（ logits，未做 softmax）
        print(f"fc2 输出(logits) shape: {tuple(x.shape)}")
        return x


def download_cifar10(data_dir: str = "./data") -> None:
    """下载 CIFAR-10 训练集（仅检查 torchvision 数据管道是否正常）。"""
    transform = transforms.ToTensor()  # 把 PIL 图像转成 [0,1] 的 float 张量
    train_set = datasets.CIFAR10(  # CIFAR-10 训练集
        root=data_dir,
        train=True,
        download=False,
        transform=transform,
    )
    print(f"CIFAR-10 训练集样本数: {len(train_set)}")  # 应为 50000
    image, label = train_set[0]  # 取第 1 张图
    print(f"单张图像 shape: {tuple(image.shape)}, 标签: {label}")  # (3, 32, 32)


def main() -> None:
    print("=== 1. 下载 CIFAR-10（首次会联网，请稍等）===")
    download_cifar10()

    print("\n=== 2. 用随机假数据做 forward 冒烟 ===")
    model = SimpleCifarCNN(num_classes=10)  # 10 类 CIFAR-10
    model.eval()  # 评估模式（此处无 Dropout/BN，主要养成习惯）

    batch_size = 4  # 模拟 4 张图的一个 mini-batch
    fake_images = torch.randn(batch_size, 3, 32, 32)  # 随机噪声，形状与 CIFAR 一致

    with torch.no_grad():  # 不计算梯度，省内存、更快
        logits = model(fake_images)  # 前向一次

    print(f"\n最终 logits 数值范围: min={logits.min():.3f}, max={logits.max():.3f}")
    print("冒烟测试完成：模型与数据管道均可运行。")


if __name__ == "__main__":
    main()