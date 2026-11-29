"""MNIST 数据加载 + 验证集划分。

论文 B.1：从 60k 训练集里随机划出 10k 做验证集调超参；调好后把验证集并回训练集
再训练 1M updates，最后在 10k 测试集评估。

提供两种模式：
- mode='tune':    返回 (train_50k, val_10k, test_10k) 用于调超参
- mode='final':   返回 (train_60k, test_10k)            用于最终训练 + 测试
"""
from __future__ import annotations
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def _to_tensor_dataset(ds):
    # 把 MNIST 的 PIL 图像转成 [0,1] 的 float tensor，标签 long
    return ds


def get_mnist_loaders(
    root: str = "data",
    mode: str = "final",
    batch_size: int = 100,
    val_size: int = 10000,
    seed: int = 0,
    num_workers: int = 2,
    pin_memory: bool = True,
):
    """返回 DataLoader 元组。

    mode='tune':  (train_loader, val_loader, test_loader)
    mode='final': (train_loader, test_loader)
    """
    tf = transforms.Compose([transforms.ToTensor()])  # [0,1]

    train_full = datasets.MNIST(root=root, train=True, download=True, transform=tf)
    test = datasets.MNIST(root=root, train=False, download=True, transform=tf)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=g)
    val_idx = perm[:val_size].tolist()
    train_idx = perm[val_size:].tolist()

    if mode == "tune":
        train_ds = Subset(train_full, train_idx)   # 50k
        val_ds = Subset(train_full, val_idx)       # 10k
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory,
                                  drop_last=True, generator=torch.Generator().manual_seed(seed + 1),
                                  persistent_workers=(num_workers > 0))
        val_loader = DataLoader(val_ds, batch_size=1000, shuffle=False,
                                num_workers=num_workers, pin_memory=pin_memory,
                                persistent_workers=(num_workers > 0))
        test_loader = DataLoader(test, batch_size=1000, shuffle=False,
                                 num_workers=num_workers, pin_memory=pin_memory,
                                 persistent_workers=(num_workers > 0))
        return train_loader, val_loader, test_loader
    elif mode == "final":
        train_loader = DataLoader(train_full, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory,
                                  drop_last=True, generator=torch.Generator().manual_seed(seed + 2),
                                  persistent_workers=(num_workers > 0))
        test_loader = DataLoader(test, batch_size=1000, shuffle=False,
                                 num_workers=num_workers, pin_memory=pin_memory,
                                 persistent_workers=(num_workers > 0))
        return train_loader, test_loader
    else:
        raise ValueError(f"unknown mode: {mode}")
