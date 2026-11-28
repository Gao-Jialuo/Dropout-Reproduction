"""
CIFAR-10 训练脚本：读取 configs/cifar10_paper.yaml，SGD + Dropout + Max-Norm。
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

from models import (
    DropoutCifarCNN,
    PAPER_DROP,
    PAPER_FC_ONLY_DROP,
    apply_max_norm,
    linear_row_norm_stats,
)
from preprocess_gcn_zca import (
    load_or_build_precomputed_arrays,
    load_or_fit_zca,
    make_gcn_zca_transform,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "cifar10_paper.yaml"


@dataclass
class TrainConfig:
    data_dir: str = ""
    dataset_name: str = "cifar10"
    num_classes: int = 10
    batch_size: int = 128
    epochs: int = 200
    lr: float = 0.01
    momentum: float = 0.95
    weight_decay: float = 0.0
    lr_input_scale: float = 0.1
    lr_decay: str = "inv"
    lr_decay_t: float = 200.0
    max_norm_c: float = 4.0
    no_dropout: bool = False
    dropout_fc_only: bool = False
    no_max_norm: bool = False
    debug_norms: bool = False
    dropout_p: Tuple[float, ...] = (0.1, 0.25, 0.25, 0.5, 0.5, 0.5)
    num_workers: int = 0
    checkpoint_dir: str = "checkpoints"
    seed: int = 42
    device: str = "cpu"
    preprocess_mode: str = "normalize"
    gcn_scale: float = 55.0
    gcn_style: str = "flat"
    zca_filter_bias: float = 0.1
    zca_cache: str = "cifar10_gcn_zca_fit.npz"
    gcn_zca_arrays_cache: str = "cifar10_gcn_zca_tensors.npz"
    gcn_zca_precompute: bool = True
    rebuild_zca: bool = False
    rebuild_gcn_zca_arrays: bool = False
    mean: List[float] = field(default_factory=lambda: [0.4914, 0.4822, 0.4465])
    std: List[float] = field(default_factory=lambda: [0.2470, 0.2435, 0.2616])
    # 特殊模式
    smoke_test: bool = False
    smoke_samples: int = 100
    smoke_epochs: int = 2
    local_e2e_test: bool = False
    local_e2e_train: int = 1000
    local_e2e_test_n: int = 200


def load_yaml_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_config_from_yaml(
    yaml_cfg: Dict[str, Any], cli: argparse.Namespace
) -> TrainConfig:
    """YAML 为主，命令行可覆盖部分训练超参。"""
    ds = yaml_cfg.get("dataset", {})
    opt = yaml_cfg.get("optimizer", {})
    reg = yaml_cfg.get("regularization", {})
    tr = yaml_cfg.get("train", {})
    pp = yaml_cfg.get("preprocess", {})
    model = yaml_cfg.get("model", {})

    dropout_p = tuple(model.get("dropout_p", TrainConfig.dropout_p))
    dropout_mode = str(model.get("dropout_mode", "all")).lower()
    if dropout_mode in ("fc", "fc_only", "fc-only"):
        dropout_fc_only_yaml = True
    elif dropout_mode in ("none", "off"):
        dropout_fc_only_yaml = False
    else:
        dropout_fc_only_yaml = False
    epochs = int(opt.get("epochs", 200))
    lr_decay = str(opt.get("lr_decay", "inv")).lower()
    lr_decay_t = float(opt.get("lr_decay_t", epochs))

    cfg = TrainConfig(
        data_dir=str(ds.get("data_dir", "")),
        dataset_name=str(ds.get("name", "cifar10")).lower(),
        num_classes=int(ds.get("num_classes", 10)),
        batch_size=int(opt.get("batch_size", 128)),
        epochs=epochs,
        lr=float(opt.get("lr", 0.01)),
        momentum=float(opt.get("momentum", 0.95)),
        weight_decay=float(opt.get("weight_decay", 0.0)),
        lr_input_scale=float(opt.get("lr_input_scale", 0.1)),
        lr_decay=lr_decay,
        lr_decay_t=lr_decay_t,
        max_norm_c=float(reg.get("max_norm_c", 4.0)),
        dropout_p=dropout_p,
        num_workers=int(tr.get("num_workers", 0)),
        checkpoint_dir=str(PROJECT_ROOT / tr.get("checkpoint_dir", "checkpoints")),
        seed=int(tr.get("seed", 42)),
        mean=list(pp.get("mean", TrainConfig().mean)),
        std=list(pp.get("std", TrainConfig().std)),
        preprocess_mode=str(pp.get("mode", "normalize")).lower(),
        gcn_scale=float(pp.get("gcn_scale", 55.0)),
        gcn_style=str(pp.get("gcn_style", "flat")),
        zca_filter_bias=float(pp.get("zca_filter_bias", 0.1)),
        zca_cache=str(pp.get("zca_cache", TrainConfig.zca_cache)),
        gcn_zca_arrays_cache=str(
            pp.get("gcn_zca_arrays_cache", TrainConfig.gcn_zca_arrays_cache)
        ),
        gcn_zca_precompute=bool(pp.get("gcn_zca_precompute", True)),
        rebuild_zca=cli.rebuild_zca,
        rebuild_gcn_zca_arrays=cli.rebuild_gcn_zca_arrays,
        device=cli.device,
        smoke_test=cli.smoke_test,
        local_e2e_test=cli.local_e2e_test,
        no_dropout=cli.no_dropout or dropout_mode == "none",
        dropout_fc_only=cli.dropout_fc_only or dropout_fc_only_yaml,
        no_max_norm=cli.no_max_norm,
        debug_norms=cli.debug_norms,
    )

    # 命令行覆盖（显式传入时）
    if cli.epochs is not None:
        cfg.epochs = cli.epochs
    if cli.batch_size is not None:
        cfg.batch_size = cli.batch_size
    if cli.lr is not None:
        cfg.lr = cli.lr
    if cli.momentum is not None:
        cfg.momentum = cli.momentum
    if cli.max_norm_c is not None:
        cfg.max_norm_c = cli.max_norm_c
    if cli.data_dir:
        cfg.data_dir = cli.data_dir

    if cfg.smoke_test:
        cfg.epochs = TrainConfig.smoke_epochs

    if cfg.local_e2e_test:
        cfg.epochs = 1
        cfg.smoke_test = False

    return cfg


def build_transform(cfg: TrainConfig, data_root: str | None = None) -> transforms.Compose:
    mode = cfg.preprocess_mode
    if cfg.smoke_test:
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=cfg.mean, std=cfg.std),
            ]
        )
    if mode in ("gcn_zca", "gcn-zca", "paper"):
        if not data_root:
            raise ValueError("gcn_zca 预处理需要 data_root")
        cache_path = Path(data_root) / cfg.zca_cache
        state = load_or_fit_zca(
            data_root=data_root,
            cache_path=cache_path,
            gcn_scale=cfg.gcn_scale,
            zca_filter_bias=cfg.zca_filter_bias,
            gcn_style=cfg.gcn_style,
            rebuild=cfg.rebuild_zca,
        )
        print(
            f"[预处理] GCN+ZCA | scale={state.gcn_scale} | style={state.gcn_style} "
            f"| zca_filter_bias={state.zca_filter_bias} | cache={cache_path.name}"
        )
        return transforms.Compose([make_gcn_zca_transform(state)])
    if mode == "normalize":
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=cfg.mean, std=cfg.std),
            ]
        )
    raise ValueError(f"未知 preprocess.mode={cfg.preprocess_mode!r}")


def resolve_dropout_drop(cfg: TrainConfig) -> Tuple[float, ...]:
    if cfg.no_dropout or cfg.smoke_test:
        return PAPER_DROP
    if cfg.dropout_fc_only:
        return PAPER_FC_ONLY_DROP
    return cfg.dropout_p


def dropout_mode_label(cfg: TrainConfig) -> str:
    if cfg.no_dropout or cfg.smoke_test:
        return "off"
    if cfg.dropout_fc_only:
        return "fc_only"
    return "all_layers"


def build_model(cfg: TrainConfig) -> DropoutCifarCNN:
    use_dropout = not cfg.smoke_test and not cfg.no_dropout
    return DropoutCifarCNN(
        num_classes=cfg.num_classes,
        dropout_drop=resolve_dropout_drop(cfg),
        use_dropout=use_dropout,
    )


def inv_lr_factor(epoch: int, cfg: TrainConfig) -> float:
    """论文 TIMIT 常用 inv：lr ∝ (1 + epoch/T)^(-1)，T>0 避免除零。"""
    if cfg.lr_decay == "none" or cfg.lr_decay == "constant":
        return 1.0
    t = max(cfg.lr_decay_t, 1.0)
    return (1.0 + epoch / t) ** (-1)


def set_epoch_learning_rate(
    optimizer: torch.optim.Optimizer, epoch: int, cfg: TrainConfig
) -> List[float]:
    """按 param_group 的 initial_lr 与 inv 因子更新 lr；返回当前各组 lr。"""
    factor = inv_lr_factor(epoch, cfg)
    lrs: List[float] = []
    for group in optimizer.param_groups:
        base = group["initial_lr"]
        group["lr"] = base * factor
        lrs.append(group["lr"])
    return lrs


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def resolve_data_dir(data_dir: str, dataset_name: str = "cifar10") -> str:
    name = dataset_name.lower()
    batch_dir = "cifar-100-batches-py" if "100" in name else "cifar-10-batches-py"
    candidates = [
        Path(data_dir),
        PROJECT_ROOT / "data",
        PROJECT_ROOT.parents[1] / "data",
    ]
    for path in candidates:
        if path.is_dir() and (path / batch_dir).is_dir():
            return str(path)
    for path in candidates:
        if path.is_dir():
            return str(path)
    return str(candidates[0])


def build_cifar_splits(
    data_root: str,
    dataset_name: str,
    transform: transforms.Compose,
) -> Tuple[datasets.CIFAR10 | datasets.CIFAR100, datasets.CIFAR10 | datasets.CIFAR100]:
    name = dataset_name.lower()
    if "100" in name:
        cls = datasets.CIFAR100
        print("[数据集] CIFAR-100")
    else:
        cls = datasets.CIFAR10
        print("[数据集] CIFAR-10")
    full_train = cls(root=data_root, train=True, download=True, transform=transform)
    full_test = cls(root=data_root, train=False, download=True, transform=transform)
    return full_train, full_test


def get_dataloaders(
    cfg: TrainConfig, transform: transforms.Compose
) -> Tuple[DataLoader, DataLoader]:
    data_root = resolve_data_dir(cfg.data_dir, cfg.dataset_name)
    full_train, full_test = build_cifar_splits(
        data_root, cfg.dataset_name, transform
    )

    train_set = full_train
    test_set = full_test

    if cfg.local_e2e_test:
        n_train = min(cfg.local_e2e_train, len(full_train))
        n_test = min(cfg.local_e2e_test_n, len(full_test))
        train_set = Subset(full_train, list(range(n_train)))
        test_set = Subset(full_test, list(range(n_test)))
        print(f"[local_e2e] 训练子集 {n_train} 张，测试子集 {n_test} 张，1 epoch，正式 SGD+Dropout+MaxNorm")

    elif cfg.smoke_test:
        n = min(cfg.smoke_samples, len(full_train))
        indices = list(range(n))
        train_set = Subset(full_train, indices)
        test_set = Subset(full_train, indices)

    effective_bs = cfg.batch_size
    if cfg.smoke_test:
        effective_bs = min(10, len(train_set))

    train_loader = DataLoader(
        train_set,
        batch_size=effective_bs,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    return train_loader, test_loader


def get_dataloaders_from_arrays(
    cfg: TrainConfig,
    train_x: "torch.Tensor",
    train_y: "torch.Tensor",
    test_x: "torch.Tensor",
    test_y: "torch.Tensor",
) -> Tuple[DataLoader, DataLoader]:
    train_set = TensorDataset(train_x, train_y)
    test_set = TensorDataset(test_x, test_y)

    if cfg.local_e2e_test:
        n_train = min(cfg.local_e2e_train, len(train_set))
        n_test = min(cfg.local_e2e_test_n, len(test_set))
        train_set = Subset(train_set, list(range(n_train)))
        test_set = Subset(test_set, list(range(n_test)))
        print(
            f"[local_e2e] 训练子集 {n_train} 张，测试子集 {n_test} 张，1 epoch，正式 SGD+Dropout+MaxNorm"
        )
    elif cfg.smoke_test:
        n = min(cfg.smoke_samples, len(train_set))
        train_set = Subset(train_set, list(range(n)))
        test_set = Subset(train_set, list(range(n)))

    effective_bs = cfg.batch_size
    if cfg.smoke_test:
        effective_bs = min(10, len(train_set))

    pin = cfg.device == "cuda"
    train_loader = DataLoader(
        train_set,
        batch_size=effective_bs,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
    )
    return train_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_norm_c: float,
    apply_max_norm_after_step: bool = True,
    repeat_batches: int = 1,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for _ in range(repeat_batches):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

            if apply_max_norm_after_step:
                apply_max_norm(model, max_norm_c)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    test_acc: float,
    yaml_path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "test_acc": test_acc,
            "config_yaml": str(yaml_path),
        },
        path,
    )


def build_optimizer(cfg: TrainConfig, model: DropoutCifarCNN) -> torch.optim.Optimizer:
    if cfg.smoke_test:
        print("[smoke_test] Adam(lr=1e-2)，Dropout/Max-Norm 关闭（与 --local_e2e_test 不同）")
        return torch.optim.Adam(model.parameters(), lr=1e-2)

    conv1_params = list(model.conv1.parameters())
    conv1_ids = {id(p) for p in conv1_params}
    other_params = [p for p in model.parameters() if id(p) not in conv1_ids]

    lr_conv1 = cfg.lr * cfg.lr_input_scale
    groups = [
        {"params": conv1_params, "lr": lr_conv1, "initial_lr": lr_conv1},
        {"params": other_params, "lr": cfg.lr, "initial_lr": cfg.lr},
    ]
    print(
        f"[训练配置] SGD base_lr={cfg.lr}, conv1_lr={lr_conv1:.5f}, "
        f"momentum={cfg.momentum}, lr_decay={cfg.lr_decay}, T={cfg.lr_decay_t}, "
        f"max_norm_c={cfg.max_norm_c}, dropout={dropout_mode_label(cfg)}, "
        f"max_norm={not cfg.no_max_norm}"
    )
    return torch.optim.SGD(
        groups,
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )


def parse_args() -> Tuple[argparse.Namespace, Path]:
    parser = argparse.ArgumentParser(description="Train Dropout CNN on CIFAR-10")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="YAML 配置文件路径",
    )
    default_data = str(PROJECT_ROOT / "data")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--momentum", type=float, default=None)
    parser.add_argument("--max-norm-c", type=float, default=None)
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="覆盖 YAML 中的 checkpoint_dir",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="100 图快速过拟合测环（非正式训练）",
    )
    parser.add_argument(
        "--local_e2e_test",
        action="store_true",
        help="1000/200 子集、1 epoch、SGD+Dropout+MaxNorm 端到端试跑",
    )
    parser.add_argument(
        "--no-dropout",
        action="store_true",
        help="调试：关闭 Dropout",
    )
    parser.add_argument(
        "--dropout-fc-only",
        action="store_true",
        help="Table 4：仅在两个 FC 层使用 Dropout (p=0.5)，input/conv 关闭",
    )
    parser.add_argument(
        "--no-max-norm",
        action="store_true",
        help="调试：关闭每步 Max-Norm",
    )
    parser.add_argument(
        "--debug-norms",
        action="store_true",
        help="调试：第 1 个 epoch 后打印 Linear 行范数统计",
    )
    parser.add_argument(
        "--rebuild-zca",
        action="store_true",
        help="强制在训练集上重新拟合 GCN+ZCA（忽略 npz 缓存）",
    )
    parser.add_argument(
        "--rebuild-gcn-zca-arrays",
        action="store_true",
        help="强制重新预计算 GCN+ZCA 全集张量缓存",
    )
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    return args, Path(args.config)


def main() -> None:
    cli, yaml_path = parse_args()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"找不到配置文件: {yaml_path}")

    yaml_cfg = load_yaml_config(yaml_path)
    if cli.no_dropout and cli.dropout_fc_only:
        raise SystemExit("不能同时使用 --no-dropout 与 --dropout-fc-only")
    cfg = train_config_from_yaml(yaml_cfg, cli)
    if cfg.no_dropout and cfg.dropout_fc_only:
        raise SystemExit("配置冲突：dropout_mode=none 与 fc_only")
    if cfg.dropout_fc_only:
        print(f"[Dropout] FC-only 模式: drop={PAPER_FC_ONLY_DROP}")

    if cli.checkpoint_dir:
        cfg.checkpoint_dir = cli.checkpoint_dir

    set_seed(cfg.seed)
    device = torch.device(
        "cuda"
        if (cli.device == "cuda" and torch.cuda.is_available())
        else "cpu"
    )

    print(f"配置文件: {yaml_path.resolve()}")
    data_root = resolve_data_dir(cfg.data_dir, cfg.dataset_name)

    use_gcn = cfg.preprocess_mode in ("gcn_zca", "gcn-zca", "paper")
    if use_gcn and not cfg.smoke_test and cfg.gcn_zca_precompute:
        cache_path = Path(data_root) / cfg.zca_cache
        state = load_or_fit_zca(
            data_root=data_root,
            cache_path=cache_path,
            gcn_scale=cfg.gcn_scale,
            zca_filter_bias=cfg.zca_filter_bias,
            gcn_style=cfg.gcn_style,
            rebuild=cfg.rebuild_zca,
        )
        print(
            f"[预处理] GCN+ZCA（预计算模式）| scale={state.gcn_scale} "
            f"| style={state.gcn_style} | zca_filter_bias={state.zca_filter_bias}"
        )
        arrays_path = Path(data_root) / cfg.gcn_zca_arrays_cache
        train_x, train_y, test_x, test_y = load_or_build_precomputed_arrays(
            data_root=data_root,
            state=state,
            cache_path=arrays_path,
            rebuild=cfg.rebuild_gcn_zca_arrays,
        )
        train_loader, test_loader = get_dataloaders_from_arrays(
            cfg,
            torch.from_numpy(train_x),
            torch.from_numpy(train_y),
            torch.from_numpy(test_x),
            torch.from_numpy(test_y),
        )
    else:
        transform = build_transform(cfg, data_root=data_root)
        train_loader, test_loader = get_dataloaders(cfg, transform)

    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(cfg, model)

    use_max_norm = not cfg.smoke_test and not cfg.no_max_norm
    repeat_batches = 10 if cfg.smoke_test else 1

    ckpt_dir = Path(cfg.checkpoint_dir)
    best_acc = 0.0
    test_acc = 0.0

    for epoch in range(1, cfg.epochs + 1):
        if not cfg.smoke_test:
            current_lrs = set_epoch_learning_rate(optimizer, epoch, cfg)
            lr_msg = ",".join(f"{v:.5f}" for v in current_lrs)
        else:
            lr_msg = "n/a"

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            cfg.max_norm_c,
            apply_max_norm_after_step=use_max_norm,
            repeat_batches=repeat_batches,
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(
            f"Epoch {epoch}/{cfg.epochs} | lr=[{lr_msg}] | "
            f"train_loss={train_loss:.4f} | test_loss={test_loss:.4f} | test_acc={test_acc:.2f}%"
        )
        if cfg.debug_norms and epoch == 1:
            stats = linear_row_norm_stats(model)
            print("[debug-norms]", stats)

        if test_acc >= best_acc:
            best_acc = test_acc
            save_checkpoint(
                ckpt_dir / "best.pt", model, optimizer, epoch, test_acc, yaml_path
            )

    save_checkpoint(ckpt_dir / "last.pt", model, optimizer, cfg.epochs, test_acc, yaml_path)
    print(f"训练结束 | best test_acc={best_acc:.2f}% | 检查点: {ckpt_dir.resolve()}")

    if cfg.local_e2e_test:
        print("[local_e2e] 流程跑通，无报错即可；精度上 GPU 再训全长。")


if __name__ == "__main__":
    main()