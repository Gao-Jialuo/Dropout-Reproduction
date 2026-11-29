import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = {"baseline": 3.95, "fc_only": 3.02, "all_layers": 2.55}
NAMES = {"baseline": "Baseline", "fc_only": "FC only", "all_layers": "All layers"}


def summarize(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    runs_by_group = {group: {} for group in PAPER}
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for config_path in sorted(runs.rglob("config.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["mode"] != "full":
            continue
        folder = config_path.parent
        group, seed = config["group"], config["seed"]
        result_path, history_path = folder / "result.json", folder / "history.csv"
        error = None
        if result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result["status"] != "complete" or (result["group"], result["seed"]) != (group, seed):
                raise ValueError(f"Result does not match the configuration in {folder}")
            error = result["test_error_pct"]
        if seed in runs_by_group[group]:
            raise ValueError(f"Duplicate formal run for {group}, seed {seed}")
        runs_by_group[group][seed] = error
        if history_path.exists():
            with history_path.open(encoding="utf-8") as source:
                history = list(csv.DictReader(source))
            ax.plot(
                [int(row["epoch"]) for row in history],
                [float(row["val_error_pct"]) for row in history],
                marker=".", label=f"{NAMES[group]} | seed {seed}",
            )

    rows = []
    for group in PAPER:
        completed = [error for error in runs_by_group[group].values() if error is not None]
        count = len(completed)
        status = "未完成"
        if count:
            status = "已完成" if count == len(runs_by_group[group]) else "部分完成"
        mean = statistics.mean(completed) if count else None
        rows.append({
            "组别": NAMES[group], "论文测试错误率（%）": f"{PAPER[group]:.2f}",
            "实测测试错误率（%）": f"{mean:.3f}" if count else "",
            "标准差（百分点）": f"{statistics.stdev(completed):.3f}" if count > 1 else "",
            "实测减论文（百分点）": f"{mean - PAPER[group]:+.3f}" if count else "",
            "完成种子数": count, "状态": status,
        })
    with (out / "results.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    columns = list(rows[0])
    lines = [
        "# SVHN Dropout 对照结果", "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(v) if v != "" else "—" for v in row.values()) + " |")
    lines.extend((
        "", "实测为已完成种子的均值，标准差使用样本标准差。各组按验证错误率最低的轮次选模型。"
        "All layers 与 FC only 的差异同时包含输入和卷积模块上的 Dropout。"
        "表格仅统计正式实验。",
        "", "[论文表 3](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf#page=10)", "",
    ))
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")
    if ax.lines:
        ax.set(xlabel="Epoch", ylabel="Validation error (%)", title="SVHN dropout comparison")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(out / "validation_error.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("report"))
    args = parser.parse_args()
    summarize(args.runs, args.out)
