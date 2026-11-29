"""Compare convolutional learning rates using validation before final evaluation."""

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

from data_svhn import atomic_json


CONV_RATES = (0.001, 0.002)
EPOCHS = 30
SEED = 3314


def train_command(data, folder, rate):
    return [
        sys.executable, "-u", str(Path(__file__).with_name("train.py")),
        "--data", str(data), "--out", str(folder), "--group", "all_layers",
        "--epochs", str(EPOCHS), "--seed", str(SEED), "--batch-size", "128",
        "--precision", "bf16", "--lr", "0.02", "--conv-lr", str(rate),
    ]


def read_history(folder):
    with (folder / "history.csv").open(newline="", encoding="utf-8") as source:
        history = list(csv.DictReader(source))
    if [int(row["epoch"]) for row in history] != list(range(1, EPOCHS + 1)):
        raise ValueError(f"Incomplete epoch history: {folder}")
    errors = [float(row["val_error_pct"]) for row in history]
    if not all(math.isfinite(error) and 0 <= error <= 100 for error in errors):
        raise ValueError(f"Invalid validation errors: {folder}")
    return errors


def plot(histories, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for rate, errors in histories.items():
        ax.plot(range(1, EPOCHS + 1), errors, label=f"Conv LR {rate:.3f}")
    ax.set(xlabel="Epoch", ylabel="Validation error (%)", title="SVHN All layers learning-rate comparison")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output / "validation_error.png", dpi=180)
    plt.close(fig)


def run(data, out):
    out.mkdir(parents=True, exist_ok=True)
    histories, candidates = {}, []
    for rate in CONV_RATES:
        name = f"conv-{rate:.3f}"
        folder = out / name
        command = train_command(data, folder, rate)
        if (folder / "latest.pt").exists():
            command.append("--resume")
        subprocess.run([*command, "--validation-only"], check=True)
        errors = read_history(folder)
        histories[rate] = errors
        best = min(errors)
        candidates.append({
            "candidate": name,
            "conv_lr": rate,
            "best_epoch": errors.index(best) + 1,
            "val_error_pct": best,
        })

    winner = min(candidates, key=lambda item: (item["val_error_pct"], item["conv_lr"]))
    selection = {"seed": SEED, "epochs": EPOCHS, "candidates": candidates, "selected": winner}
    atomic_json(out / "selection.json", selection)
    print(f"Validation selection: {selection}", flush=True)
    plot(histories, out)

    folder = out / winner["candidate"]
    test_result = folder / "result.json"
    if not test_result.exists():
        subprocess.run([*train_command(data, folder, winner["conv_lr"]), "--resume"], check=True)
    report = json.loads(test_result.read_text(encoding="utf-8"))
    for key in ("best_epoch", "val_error_pct"):
        if report[key] != winner[key]:
            raise ValueError("Test run did not use the validation-selected checkpoint.")
    if report["seed"] != SEED or report["epochs"] != EPOCHS or report["test_samples"] != 26_032:
        raise ValueError("Test run configuration does not match the trial.")
    atomic_json(out / "comparison.json", {
        **selection,
        "prior_test_error_pct": 100 * 807 / 26_032,
        "paper_test_error_pct": 2.55,
        "test": report,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)
