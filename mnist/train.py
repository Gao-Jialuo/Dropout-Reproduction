"""Single-experiment training loop.

Follows Appendix B.1:
1. (optional) mode='tune': 50k train + 10k val for hyperparameter search
2. mode='final': train on all 60k for 1M updates, then evaluate on 10k test

Supports Dropout (retain probability), max-norm (c), and momentum SGD.
Periodically logs test error for Fig. 4-style curves.
"""
from __future__ import annotations
import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import yaml

from dataset import get_mnist_loaders
from model import MLP
from maxnorm import apply_max_norm_after_step


@dataclass
class TrainConfig:
    label: str = ""
    paper_error: float = float("nan")
    in_dim: int = 784
    n_classes: int = 10
    hidden_layers: list = None
    activation: str = "relu"
    p_hidden: Optional[float] = 0.5
    p_input: Optional[float] = 0.8
    max_norm_c: Optional[float] = 2.0
    init: str = "auto"
    batch_size: int = 100
    n_updates: int = 1_000_000
    lr: float = 1.0
    momentum: float = 0.95
    seed: int = 0
    eval_every: int = 5000
    log_every: int = 1000
    data_root: str = "data"
    mode: str = "final"  # 'final' or 'tune'
    val_size: int = 10000
    num_workers: int = 2


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    model.train()
    return 1.0 - correct / total  # error rate


def infinite_loader(loader):
    """Infinite iterator over a DataLoader (train by update count)."""
    while True:
        for batch in loader:
            yield batch


def train_one_experiment(cfg: TrainConfig, exp_name: str, out_dir: str = "results") -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}\n[{exp_name}] {cfg.label}\n  paper error: {cfg.paper_error}%\n  device: {device}\n{'='*70}")

    set_seed(cfg.seed)

    if cfg.mode == "tune":
        train_loader, val_loader, test_loader = get_mnist_loaders(
            root=cfg.data_root, mode="tune", batch_size=cfg.batch_size,
            val_size=cfg.val_size, seed=cfg.seed, num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"))
    else:
        train_loader, test_loader = get_mnist_loaders(
            root=cfg.data_root, mode="final", batch_size=cfg.batch_size,
            seed=cfg.seed, num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"))
        val_loader = None

    model = MLP(
        in_dim=cfg.in_dim,
        n_classes=cfg.n_classes,
        hidden_layers=cfg.hidden_layers,
        activation=cfg.activation,
        p_hidden=cfg.p_hidden,
        p_input=cfg.p_input,
        init=cfg.init,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params: {n_params:,}")

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)
    if cfg.max_norm_c is not None:
        apply_max_norm_after_step(optimizer, [model], c=cfg.max_norm_c)

    criterion = nn.CrossEntropyLoss()

    data_iter = infinite_loader(train_loader)
    model.train()
    history = {"step": [], "train_loss": [], "test_error": [], "val_error": []}
    best_test_err = float("inf")
    running_loss = 0.0
    running_count = 0
    t0 = time.time()

    for step in range(1, cfg.n_updates + 1):
        x, y = next(data_iter)
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()  # max-norm applied inside the patched step

        running_loss += loss.item()
        running_count += 1

        if step % cfg.log_every == 0:
            avg = running_loss / running_count
            running_loss = 0.0
            running_count = 0
            if step % (cfg.log_every * 10) == 0:
                elapsed = time.time() - t0
                speed = step / elapsed
                print(f"  step {step:>8d}/{cfg.n_updates}  loss {avg:.4f}  "
                      f"({speed:.1f} it/s, {elapsed/60:.1f} min)")

        if step % cfg.eval_every == 0 or step == cfg.n_updates:
            test_err = evaluate(model, test_loader, device)
            history["step"].append(step)
            history["train_loss"].append(None)
            history["test_error"].append(test_err * 100)
            if val_loader is not None:
                val_err = evaluate(model, val_loader, device)
                history["val_error"].append(val_err * 100)
            else:
                history["val_error"].append(None)
            best_test_err = min(best_test_err, test_err)
            print(f"  [eval] step {step:>8d}  test_err {test_err*100:.2f}%  "
                  f"(best {best_test_err*100:.2f}%)")

    final_test_err = evaluate(model, test_loader, device)
    print(f"\n  FINAL test error: {final_test_err*100:.2f}%  "
          f"(paper: {cfg.paper_error}%)")

    result = {
        "exp_name": exp_name,
        "label": cfg.label,
        "paper_error": cfg.paper_error,
        "final_test_error": final_test_err * 100,
        "best_test_error": best_test_err * 100,
        "n_params": n_params,
        "n_updates": cfg.n_updates,
        "time_min": (time.time() - t0) / 60,
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{exp_name}_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out_dir, f"{exp_name}_history.json"), "w") as f:
        json.dump(history, f)
    torch.save(model.state_dict(), os.path.join(out_dir, f"{exp_name}_model.pt"))

    return result


def load_config(yaml_path: str, exp_name: str) -> TrainConfig:
    with open(yaml_path) as f:
        cfg_all = yaml.safe_load(f)
    defaults = cfg_all.get("defaults", {})
    exp = cfg_all["experiments"][exp_name]
    merged = {**defaults, **exp}
    return TrainConfig(**merged)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/table2.yaml")
    parser.add_argument("--exp", required=True, help="experiment key in yaml")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--mode", default=None, choices=["final", "tune"])
    parser.add_argument("--n_updates", type=int, default=None,
                        help="override n_updates (e.g. for a quick smoke test)")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, args.exp)
    if args.mode is not None:
        cfg.mode = args.mode
    if args.n_updates is not None:
        cfg.n_updates = args.n_updates
    if args.lr is not None:
        cfg.lr = args.lr
    if args.seed is not None:
        cfg.seed = args.seed

    train_one_experiment(cfg, args.exp, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
