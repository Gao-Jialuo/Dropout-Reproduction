"""Run Table 2 experiments and write a summary CSV plus training curves.

By default runs exp1, exp2, exp4, and exp6 (1M updates each; paper errors
1.60 / 1.35 / 1.06 / 1.01). exp3 / exp5 / exp7 remain in configs/table2.yaml
and can be enabled with --only or --all.

Usage:
    python run_table2.py                          # default: exp1 exp2 exp4 exp6
    python run_table2.py --only exp1 exp4 exp6    # selected experiments
    python run_table2.py --all                    # all 7 experiments
    python run_table2.py --n_updates 50000        # quick debug run
"""
from __future__ import annotations
import argparse
import json
import os
import time

import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import load_config, train_one_experiment

DEFAULT_EXPERIMENTS = [
    "exp1_standard_logistic_800",
    "exp2_dropout_logistic_1024",
    "exp4_dropout_relu_maxnorm_1024",
    "exp6_dropout_relu_maxnorm_4096",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/table2.yaml")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--only", nargs="+", default=None,
                        help="run only these experiment names (overrides default)")
    parser.add_argument("--all", action="store_true",
                        help="run every experiment in the YAML (including exp3/exp5/exp7)")
    parser.add_argument("--n_updates", type=int, default=None,
                        help="override n_updates (for debugging)")
    parser.add_argument("--mode", default="final", choices=["final", "tune"])
    parser.add_argument("--skip_done", action="store_true",
                        help="skip experiments that already have a result JSON")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg_all = yaml.safe_load(f)
    all_names = list(cfg_all["experiments"].keys())
    if args.only:
        # Accept short names (exp1) or full keys (exp1_standard_logistic_800)
        exp_names = [
            n for n in all_names
            if n in args.only or any(n.startswith(a + "_") for a in args.only)
        ]
        if not exp_names:
            print(f"[error] --only {args.only} matched no experiments. Available: {all_names}")
            return
    elif args.all:
        exp_names = all_names
    else:
        exp_names = [n for n in all_names if n in DEFAULT_EXPERIMENTS]

    os.makedirs(args.out_dir, exist_ok=True)

    results = []
    t_start = time.time()
    for name in exp_names:
        out_json = os.path.join(args.out_dir, f"{name}_result.json")
        if args.skip_done and os.path.exists(out_json):
            with open(out_json) as f:
                results.append(json.load(f))
            print(f"[skip done] {name}")
            continue

        cfg = load_config(args.config, name)
        cfg.mode = args.mode
        if args.n_updates is not None:
            cfg.n_updates = args.n_updates
        res = train_one_experiment(cfg, name, out_dir=args.out_dir)
        results.append(res)

    if not results:
        print("[error] no experiment results; skipping summary table.")
        return
    df = pd.DataFrame(results)
    cols = ["exp_name", "label", "paper_error", "final_test_error",
            "best_test_error", "n_params", "n_updates", "time_min"]
    df = df[[c for c in cols if c in df.columns]]
    df = df.rename(columns={
        "exp_name": "Experiment",
        "label": "Method",
        "paper_error": "Paper Error %",
        "final_test_error": "Final Error %",
        "best_test_error": "Best Error %",
        "n_params": "Params",
        "n_updates": "Updates",
        "time_min": "Time (min)",
    })
    csv_path = os.path.join(args.out_dir, "table2_reproduced.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved summary CSV: {csv_path}")
    print(df.to_string(index=False))

    plt.figure(figsize=(9, 5.5))
    for name in exp_names:
        hist_path = os.path.join(args.out_dir, f"{name}_history.json")
        if not os.path.exists(hist_path):
            continue
        with open(hist_path) as f:
            hist = json.load(f)
        label = cfg_all["experiments"][name].get("label", name)
        plt.plot(hist["step"], hist["test_error"], label=label, lw=1)
    plt.xlabel("Number of weight updates")
    plt.ylabel("Classification Error %")
    plt.title("Dropout on MNIST (Table 2 reproduction): test error vs updates")
    plt.legend(fontsize=7, loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    png_path = os.path.join(args.out_dir, "table2_curves.png")
    plt.savefig(png_path, dpi=150)
    print(f"Saved curves PNG: {png_path}")

    print(f"\nTotal wall time: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
