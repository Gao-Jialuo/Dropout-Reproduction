import argparse
import csv
import math
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data_svhn import atomic_json, load, pack, subsets


DROPOUT = {
    "baseline": (0, 0, 0, 0, 0, 0),
    "fc_only": (0, 0, 0, 0, 0.5, 0.5),
    "all_layers": (0.1, 0.25, 0.25, 0.5, 0.5, 0.5),
}


class SVHNCNN(nn.Sequential):
    def __init__(self, group):
        p = DROPOUT[group]
        super().__init__(
            nn.Dropout(p[0]),
            nn.Conv2d(3, 96, 5, padding=2), nn.ReLU(), nn.MaxPool2d(3, 2), nn.Dropout(p[1]),
            nn.Conv2d(96, 128, 5, padding=2), nn.ReLU(), nn.MaxPool2d(3, 2), nn.Dropout(p[2]),
            nn.Conv2d(128, 256, 5, padding=2), nn.ReLU(), nn.MaxPool2d(3, 2), nn.Dropout(p[3]),
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 2048), nn.ReLU(), nn.Dropout(p[4]),
            nn.Linear(2048, 2048), nn.ReLU(), nn.Dropout(p[5]),
            nn.Linear(2048, 10),
        )

    @torch.no_grad()
    def project(self):
        for layer in self:
            if not isinstance(layer, (nn.Conv2d, nn.Linear)):
                continue
            weight = layer.weight
            dims = tuple(range(1, weight.ndim))
            norm = torch.linalg.vector_norm(weight, dim=dims, keepdim=True)
            weight.mul_(4 / norm.clamp_min(4))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tensor_data(images, labels, device):
    return images.to(device), labels.to(device)


def batches(data, ids, batch_size, mean, std):
    images, labels = data
    for rows in ids.split(batch_size):
        x = images.index_select(0, rows).to(torch.float32)
        yield x.sub_(mean).div_(std).permute(0, 3, 1, 2), labels.index_select(0, rows)


@torch.inference_mode()
def evaluate(model, loader, device, dtype):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    count = 0
    for x, y in loader:
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
        totals[0] += loss
        totals[1] += (logits.argmax(1) != y).sum()
        count += len(y)
    loss, wrong = totals.tolist()
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite evaluation loss")
    return loss / count, 100 * wrong / count


def save_state(path, state):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as output:
        torch.save(state, output)
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


def csv_history(path, history):
    if history:
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        temp.replace(path)


def lr_at(step, per_epoch, epochs, lr):
    if step < per_epoch:
        return lr * (0.1 + 0.9 * (step + 1) / per_epoch)
    phase = (step - per_epoch + 1) / max(1, per_epoch * (epochs - 1))
    return lr * (0.01 + 0.99 * (1 + math.cos(math.pi * phase)) / 2)


def run(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a GPU runtime or --device cpu for smoke testing.")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    if dtype is not None and device.type != "cuda":
        raise ValueError("Use --precision fp32 with CPU")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16. Use --precision fp16 or fp32.")
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"
    if latest.exists() != args.resume:
        raise ValueError("Use --resume for an existing checkpoint or choose a new --out directory.")

    start = time.perf_counter()
    images, labels, indices, metadata = subsets(args.data, args.mode == "smoke")
    data = tensor_data(images, labels, device)
    del images, labels
    train = torch.from_numpy(indices["train"])
    val = torch.from_numpy(indices["val"]).to(device)
    mean = torch.tensor(metadata["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(metadata["std"], dtype=torch.float32, device=device)
    per_epoch = math.ceil(len(train) / args.batch_size)
    config = {
        "group": args.group, "seed": args.seed, "mode": args.mode,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "momentum": 0.95, "max_norm": 4, "precision": args.precision,
        "device_type": device.type, "split": metadata,
        "dropout": list(DROPOUT[args.group]),
    }
    if args.conv_lr is not None:
        config["conv_lr"] = args.conv_lr
    torch.manual_seed(args.seed)
    model = SVHNCNN(args.group).to(device, memory_format=torch.channels_last)
    parameters = model.parameters()
    if args.conv_lr is not None:
        parameters = [
            {"params": [p for layer in model if isinstance(layer, nn.Conv2d)
                        for p in layer.parameters()], "lr": args.conv_lr},
            {"params": [p for layer in model if isinstance(layer, nn.Linear)
                        for p in layer.parameters()]},
        ]
    optimizer = torch.optim.SGD(parameters, lr=args.lr, momentum=0.95)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    state = {
        "epoch": 0, "batch": 0, "step": 0, "samples": 0, "loss_sum": 0.0,
        "training_seconds": 0.0, "history": [], "best": None,
    }
    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("The resume configuration or dataset differs from the checkpoint.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        state = saved["progress"]
        csv_history(args.out / "history.csv", state["history"])
    host = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()
    atomic_json(args.out / "config.json", {
        **config, "host": host, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "parameters": sum(w.numel() for w in model.parameters()),
    })

    def checkpoint():
        save_state(latest, {
            "config": config, "progress": state, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })
        csv_history(args.out / "history.csv", state["history"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(state["epoch"], args.epochs):
        model.train()
        rng = torch.Generator().manual_seed(args.seed + epoch)
        ids = train[torch.randperm(len(train), generator=rng)].to(device)
        first_batch = state["batch"]
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        samples = 0
        sync(device)
        tick = time.perf_counter()
        loader = batches(data, ids[first_batch * args.batch_size:], args.batch_size, mean, std)
        for batch, (x, y) in enumerate(loader, start=first_batch + 1):
            rate = lr_at(state["step"], per_epoch, args.epochs, args.lr)
            optimizer.param_groups[-1]["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            model.project()
            loss_sum += loss.detach() * len(y)
            samples += len(y)
            state["batch"] = batch
            state["step"] += 1
            stop = args.stop_after is not None and state["step"] >= args.stop_after
            if batch % args.checkpoint_every and batch != per_epoch and not stop:
                continue
            segment_loss = loss_sum.item()
            if not math.isfinite(segment_loss):
                raise RuntimeError("Non-finite training loss. The previous checkpoint is intact.")
            elapsed = time.perf_counter() - tick
            state["training_seconds"] += elapsed
            state["loss_sum"] += segment_loss
            state["samples"] += samples
            peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
            progress = {
                "epoch": epoch + 1, "batch": batch, "batches_per_epoch": per_epoch,
                "step": state["step"], "train_samples": state["samples"],
                "train_loss": state["loss_sum"] / state["samples"],
                "segment_images_per_second": samples / elapsed,
                "peak_allocated_mib": peak, "training_seconds": state["training_seconds"],
            }
            print(progress, flush=True)
            if args.mode == "speed":
                if stop or batch == per_epoch:
                    atomic_json(args.out / "benchmark.json", {
                        **progress,
                        "estimated_epoch_seconds": len(train) / (state["samples"] / state["training_seconds"]),
                        "elapsed_wall_seconds": time.perf_counter() - start,
                    })
                    return
            elif batch != per_epoch:
                checkpoint()
                if stop:
                    return
            loss_sum.zero_()
            samples = 0
            tick = time.perf_counter()

        val_loss, error = evaluate(model, batches(data, val, args.batch_size, mean, std), device, dtype)
        row = {
            "epoch": epoch + 1, "steps": state["step"], "learning_rate": rate,
            "train_loss": state["loss_sum"] / state["samples"], "val_loss": val_loss,
            "val_error_pct": error, "training_seconds": state["training_seconds"],
        }
        if args.conv_lr is not None:
            row["conv_learning_rate"] = optimizer.param_groups[0]["lr"]
        state["history"].append(row)
        if state["best"] is None or error < state["best"]["error_pct"]:
            state["best"] = {
                "epoch": epoch + 1, "error_pct": error,
                "weights": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            }
        state.update(epoch=epoch + 1, batch=0, samples=0, loss_sum=0.0)
        checkpoint()
        print(row, flush=True)
        if args.stop_after is not None and state["step"] >= args.stop_after:
            break

    if state["epoch"] == args.epochs and args.mode == "full" and not args.validation_only:
        best = state["best"]
        model.load_state_dict(best["weights"])
        del data
        test = tensor_data(*pack(load(args.data, "test")), device)
        test_ids = torch.arange(len(test[1]), device=device)
        test_loss, error = evaluate(model, batches(test, test_ids, args.batch_size, mean, std), device, dtype)
        result = {
            "group": args.group, "seed": args.seed, "status": "complete",
            "epochs": args.epochs, "best_epoch": best["epoch"], "val_error_pct": best["error_pct"],
            "test_samples": len(test[1]), "test_error_pct": error, "test_loss": test_loss,
            "training_seconds": state["training_seconds"],
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(args.out / "result.json", result)
        print(result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", choices=DROPOUT, required=True)
    parser.add_argument("--mode", choices=["full", "smoke", "speed"], default="full")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--conv-lr", type=float,
                        help="Use a separate, constant learning rate for convolutional layers.")
    parser.add_argument("--seed", type=int, default=3314)
    parser.add_argument("--checkpoint-every", type=int, default=300)
    parser.add_argument("--stop-after", type=int, help="Pause after this many total updates.")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validation-only", action="store_true",
                        help="Train and validate without accessing the test split.")
    args = parser.parse_args()
    if args.mode == "speed" and args.stop_after is None:
        args.stop_after = 320
    numeric = (args.epochs, args.batch_size, args.checkpoint_every, args.lr, args.stop_after or 1)
    if min(numeric) <= 0 or args.stop_after == 0:
        parser.error("Epochs, batch size, LR, checkpoint interval and stop-after must be positive.")
    if args.conv_lr is not None and (
        not math.isfinite(args.conv_lr) or args.conv_lr <= 0
    ):
        parser.error("--conv-lr must be finite and positive.")
    run(args)


if __name__ == "__main__":
    main()

