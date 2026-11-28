"""
CIFAR-10 预处理：GCN + 在训练集上拟合的 ZCA whitening（附录 B.3）。

GCN 两种模式：
  - flat：展平 3072 维减均值，再 L2/scale（Toronto / Goodfellow 复现常用，默认）
  - per_channel：每通道减均值后再 L2/scale（更贴 B.3 文字描述）
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import datasets


@dataclass(frozen=True)
class ZCAState:
    """ZCA 参数；在训练集 GCN 特征上拟合，train/test 共用。"""

    zca_mean: np.ndarray  # (3072,)
    zca_matrix: np.ndarray  # (3072, 3072)
    gcn_scale: float
    zca_filter_bias: float
    gcn_style: str = "flat"

    def metadata_match(
        self, gcn_scale: float, zca_filter_bias: float, gcn_style: str
    ) -> bool:
        return (
            self.gcn_scale == gcn_scale
            and self.zca_filter_bias == zca_filter_bias
            and self.gcn_style == gcn_style
        )


def pil_to_chw_float(pil_img: Image.Image) -> np.ndarray:
    """HWC uint8 PIL → CHW float32，像素 0–255。"""
    arr = np.asarray(pil_img, dtype=np.float32)
    return np.transpose(arr, (2, 0, 1))


def global_contrast_normalize_chw(
    chw: np.ndarray,
    scale: float = 55.0,
    min_divisor: float = 1e-8,
) -> np.ndarray:
    """
    论文 B.3：每个颜色通道减去该图该通道像素均值；
    再对整幅图按 L2/scale 做对比度归一化（scale 默认 55）。
    """
    x = chw.astype(np.float64, copy=True)
    for c in range(x.shape[0]):
        x[c] -= x[c].mean()
    normalizer = float(np.sqrt((x**2).sum())) / scale
    if normalizer < min_divisor:
        normalizer = 1.0
    x /= normalizer
    return x.astype(np.float32, copy=False)


def global_contrast_normalize_flat_chw(
    chw: np.ndarray,
    scale: float = 55.0,
    min_divisor: float = 1e-8,
) -> np.ndarray:
    """展平全图像素减均值，再按 L2/scale 归一化（Toronto 开源预处理）。"""
    flat = chw.reshape(-1).astype(np.float64)
    flat -= flat.mean()
    normalizer = float(np.sqrt((flat**2).sum())) / scale
    if normalizer < min_divisor:
        normalizer = 1.0
    flat /= normalizer
    return flat.astype(np.float32).reshape(3, 32, 32)


def apply_gcn(chw: np.ndarray, gcn_scale: float, gcn_style: str) -> np.ndarray:
    style = gcn_style.lower()
    if style == "flat":
        return global_contrast_normalize_flat_chw(chw, scale=gcn_scale)
    if style in ("per_channel", "channel"):
        return global_contrast_normalize_chw(chw, scale=gcn_scale)
    raise ValueError(f"未知 gcn_style={gcn_style!r}")


def flat_cifar_chw(chw: np.ndarray) -> np.ndarray:
    """CHW → 3072 向量（与 CIFAR 原始 R/G/B 展平顺序一致）。"""
    return chw.reshape(-1)


def unflat_to_chw(flat: np.ndarray) -> np.ndarray:
    return flat.reshape(3, 32, 32)


def fit_zca_on_gcn(
    gcn_rows: np.ndarray,
    filter_bias: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在 (N, 3072) 的 GCN 特征上拟合 ZCA。
    transform(x) = (x - mean) @ W
    """
    if gcn_rows.ndim != 2 or gcn_rows.shape[1] != 3072:
        raise ValueError(f"期望 gcn_rows 形状 (N, 3072)，得到 {gcn_rows.shape}")

    mean_x = gcn_rows.mean(axis=0, dtype=np.float64)
    centered = gcn_rows.astype(np.float64) - mean_x
    # rowvar=False: 每列一个特征
    cov = np.cov(centered, rowvar=False)
    diag = filter_bias * np.eye(cov.shape[0], dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(cov + diag)
    if np.isnan(eigenvalues).any():
        raise ValueError("ZCA 协方差特征值含 NaN")
    eigenvalues = np.clip(eigenvalues, 1e-8, None)
    d_inv_sqrt = np.diag((eigenvalues ** (-0.5)))
    w = eigenvectors @ d_inv_sqrt @ eigenvectors.T
    return mean_x.astype(np.float32), w.astype(np.float32)


def apply_gcn_zca(chw: np.ndarray, state: ZCAState) -> np.ndarray:
    gcn = apply_gcn(chw, state.gcn_scale, state.gcn_style)
    flat = flat_cifar_chw(gcn)
    whitened = (flat - state.zca_mean) @ state.zca_matrix
    return unflat_to_chw(whitened)


class GCNZCATransform:
    """torchvision 用：PIL → GCN+ZCA → float tensor CHW。"""

    def __init__(self, state: ZCAState) -> None:
        self.state = state

    def __call__(self, pil_img: Image.Image) -> torch.Tensor:
        chw = apply_gcn_zca(pil_to_chw_float(pil_img), self.state)
        return torch.from_numpy(chw)


def _collect_gcn_train_matrix(
    data_root: str,
    gcn_scale: float,
    gcn_style: str = "flat",
    max_samples: int | None = None,
) -> np.ndarray:
    ds = datasets.CIFAR10(root=data_root, train=True, download=True, transform=None)
    n = len(ds) if max_samples is None else min(max_samples, len(ds))
    rows = np.empty((n, 3072), dtype=np.float32)
    t0 = time.time()
    for i in range(n):
        pil_img, _ = ds[i]
        chw = apply_gcn(pil_to_chw_float(pil_img), gcn_scale, gcn_style)
        rows[i] = flat_cifar_chw(chw)
        if (i + 1) % 10000 == 0:
            print(f"[gcn_zca] GCN 训练特征 {i + 1}/{n} …")
    print(f"[gcn_zca] GCN 特征完成，用时 {time.time() - t0:.1f}s")
    return rows


def save_zca_state(path: Path, state: ZCAState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        zca_mean=state.zca_mean,
        zca_matrix=state.zca_matrix,
        gcn_scale=np.float32(state.gcn_scale),
        zca_filter_bias=np.float32(state.zca_filter_bias),
        gcn_style=np.asarray(state.gcn_style),
    )
    print(f"[gcn_zca] 已保存 ZCA 参数: {path.resolve()}")


def load_zca_state(path: Path) -> ZCAState:
    data = np.load(path)
    gcn_style = "per_channel"
    if "gcn_style" in data.files:
        gcn_style = str(data["gcn_style"].item())
    return ZCAState(
        zca_mean=data["zca_mean"],
        zca_matrix=data["zca_matrix"],
        gcn_scale=float(data["gcn_scale"]),
        zca_filter_bias=float(data["zca_filter_bias"]),
        gcn_style=gcn_style,
    )


def load_or_fit_zca(
    data_root: str,
    cache_path: Path,
    gcn_scale: float = 55.0,
    zca_filter_bias: float = 0.1,
    gcn_style: str = "flat",
    rebuild: bool = False,
) -> ZCAState:
    if cache_path.is_file() and not rebuild:
        state = load_zca_state(cache_path)
        if state.metadata_match(gcn_scale, zca_filter_bias, gcn_style):
            print(f"[gcn_zca] 加载缓存: {cache_path.resolve()}")
            return state
        print("[gcn_zca] 缓存超参与配置不一致，重新拟合 ZCA")

    print(
        f"[gcn_zca] 在 CIFAR-10 训练集上拟合 ZCA "
        f"(gcn_scale={gcn_scale}, filter_bias={zca_filter_bias}, style={gcn_style}) …"
    )
    gcn_rows = _collect_gcn_train_matrix(
        data_root, gcn_scale=gcn_scale, gcn_style=gcn_style
    )
    t0 = time.time()
    zca_mean, zca_matrix = fit_zca_on_gcn(gcn_rows, filter_bias=zca_filter_bias)
    print(f"[gcn_zca] ZCA 拟合完成，用时 {time.time() - t0:.1f}s")
    state = ZCAState(
        zca_mean=zca_mean,
        zca_matrix=zca_matrix,
        gcn_scale=gcn_scale,
        zca_filter_bias=zca_filter_bias,
        gcn_style=gcn_style,
    )
    save_zca_state(cache_path, state)
    return state


def make_gcn_zca_transform(state: ZCAState) -> Callable[..., torch.Tensor]:
    return GCNZCATransform(state)


def _preprocess_split(
    data_root: str,
    state: ZCAState,
    train: bool,
    log_every: int = 10000,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = datasets.CIFAR10(root=data_root, train=train, download=True, transform=None)
    n = len(ds)
    images = np.empty((n, 3, 32, 32), dtype=np.float32)
    labels = np.empty((n,), dtype=np.int64)
    tag = "训练" if train else "测试"
    t0 = time.time()
    for i in range(n):
        pil_img, label = ds[i]
        images[i] = apply_gcn_zca(pil_to_chw_float(pil_img), state)
        labels[i] = label
        if log_every and (i + 1) % log_every == 0:
            print(f"[gcn_zca] 预计算 {tag} {i + 1}/{n} …")
    print(f"[gcn_zca] 预计算 {tag}集 {n} 张完成，用时 {time.time() - t0:.1f}s")
    return images, labels


def save_precomputed_arrays(
    path: Path,
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    state: ZCAState,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        gcn_scale=np.float32(state.gcn_scale),
        zca_filter_bias=np.float32(state.zca_filter_bias),
        gcn_style=np.asarray(state.gcn_style),
    )
    print(f"[gcn_zca] 已保存预计算张量: {path.resolve()}")


def load_or_build_precomputed_arrays(
    data_root: str,
    state: ZCAState,
    cache_path: Path,
    rebuild: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    一次性把全数据 GCN+ZCA 算好并存盘；训练时直接读内存，避免每样本 3072×3072 矩阵乘。
    """
    if cache_path.is_file() and not rebuild:
        data = np.load(cache_path)
        style_ok = (
            str(data["gcn_style"].item()) == state.gcn_style
            if "gcn_style" in data.files
            else state.gcn_style == "per_channel"
        )
        if (
            float(data["gcn_scale"]) == state.gcn_scale
            and float(data["zca_filter_bias"]) == state.zca_filter_bias
            and style_ok
        ):
            print(f"[gcn_zca] 加载预计算数据: {cache_path.resolve()}")
            return data["train_x"], data["train_y"], data["test_x"], data["test_y"]
        print("[gcn_zca] 预计算缓存超参不一致，重新生成")

    print("[gcn_zca] 首次运行：预计算 train/test（约 2～5 分钟，仅一次）…")
    train_x, train_y = _preprocess_split(data_root, state, train=True)
    test_x, test_y = _preprocess_split(data_root, state, train=False, log_every=5000)
    save_precomputed_arrays(cache_path, train_x, train_y, test_x, test_y, state)
    return train_x, train_y, test_x, test_y