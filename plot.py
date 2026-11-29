"""画训练曲线（Fig 4 风格）：test error vs number of weight updates。"""
from __future__ import annotations
import json
import os
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(exp_names: list[str], results_dir: str, out_path: str,
                 title: str = "Test error vs weight updates"):
    plt.figure(figsize=(8, 5))
    for name in exp_names:
        hist_path = os.path.join(results_dir, f"{name}_history.json")
        if not os.path.exists(hist_path):
            print(f"  [skip] {hist_path} not found")
            continue
        with open(hist_path) as f:
            hist = json.load(f)
        steps = hist["step"]
        errs = hist["test_error"]
        plt.plot(steps, errs, label=name, lw=1)

    plt.xlabel("Number of weight updates")
    plt.ylabel("Classification Error %")
    plt.title(title)
    plt.legend(fontsize=8, loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps", nargs="+", required=True,
                        help="experiment names to plot")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out", default="results/training_curves.png")
    parser.add_argument("--title", default="Test error vs weight updates")
    args = parser.parse_args()
    plot_history(args.exps, args.results_dir, args.out, args.title)


if __name__ == "__main__":
    main()
