"""MNIST loaders with the paper's validation split protocol.

Appendix B.1: hold out 10k random training images for hyperparameter tuning,
then merge them back and train for 1M updates before evaluating on the 10k test set.

Modes:
- mode='tune':  returns (train_50k, val_10k, test_10k) for tuning
- mode='final': returns (train_60k, test_10k) for the final run
"""
from __future__ import annotations
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_mnist_loaders(
    root: str = "data",
    mode: str = "final",
    batch_size: int = 100,
    val_size: int = 10000,
    seed: int = 0,
    num_workers: int = 2,
    pin_memory: bool = True,
):
    """Return DataLoader tuples.

    mode='tune':  (train_loader, val_loader, test_loader)
    mode='final': (train_loader, test_loader)
    """
    tf = transforms.Compose([transforms.ToTensor()])  # [0, 1]

    train_full = datasets.MNIST(root=root, train=True, download=True, transform=tf)
    test = datasets.MNIST(root=root, train=False, download=True, transform=tf)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=g)
    val_idx = perm[:val_size].tolist()
    train_idx = perm[val_size:].tolist()

    if mode == "tune":
        train_ds = Subset(train_full, train_idx)  # 50k
        val_ds = Subset(train_full, val_idx)      # 10k
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
            drop_last=True, generator=torch.Generator().manual_seed(seed + 1),
            persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            val_ds, batch_size=1000, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )
        test_loader = DataLoader(
            test, batch_size=1000, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )
        return train_loader, val_loader, test_loader
    elif mode == "final":
        train_loader = DataLoader(
            train_full, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
            drop_last=True, generator=torch.Generator().manual_seed(seed + 2),
            persistent_workers=(num_workers > 0),
        )
        test_loader = DataLoader(
            test, batch_size=1000, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )
        return train_loader, test_loader
    else:
        raise ValueError(f"unknown mode: {mode}")
