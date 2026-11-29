# Dropout 论文 6.1.1 MNIST 复现

复现 *Srivastava et al., 2014 — "Dropout: A Simple Way to Prevent Neural Networks from Overfitting"* 中 **Section 6.1.1 (MNIST)** 的 **Table 2**（共 7 行 permutation-invariant 全连接网络结果）。

## 论文实验设定（来自正文 6.1.1 + 附录 B.1）

- **数据**：MNIST（60k 训练 / 10k 测试，28×28）。从训练集随机划出 10k 做验证集调超参；调好后把验证集并回训练集，再训练 **1,000,000 次 weight updates**，最后在测试集评估。
- **Dropout 概率（保留率 p）**：所有隐藏层 `p=0.5`，输入层 `p=0.8`。
- **优化器**：带动量的 SGD，**momentum = 0.95**；学习率要比标准网络大 10–100 倍。
- **Max-norm 约束**：`c = 2`，对每个隐藏单元的 incoming weight 向量 L2 范数做上限约束，每个 step 后投影。
- **激活函数**：Logistic (Sigmoid) 或 ReLU。
- **网络**：全连接（permutation invariant，不使用 2-D 空间结构）。

## 复现的 7 行结果

| # | Method | Unit | Architecture | 论文 Error % |
|---|--------|------|--------------|-------------|
| 1 | Standard NN | Logistic | 2 层, 800 | 1.60 |
| 2 | Dropout NN | Logistic | 3 层, 1024 | 1.35 |
| 3 | Dropout NN | ReLU | 3 层, 1024 | 1.25 |
| 4 | Dropout NN + max-norm | ReLU | 3 层, 1024 | 1.06 |
| 5 | Dropout NN + max-norm | ReLU | 3 层, 2048 | 1.04 |
| 6 | Dropout NN + max-norm | ReLU | 2 层, 4096 | 1.01 |
| 7 | Dropout NN + max-norm | ReLU | 2 层, 8192 | 0.95 |

## 文件结构

```
dropout-mnist/
├── README.md
├── requirements.txt
├── data/                  # MNIST 自动下载到这里
├── results/               # 日志、训练曲线、最终结果
├── configs/
│   └── table2.yaml        # 7 个实验的超参配置
├── model.py               # MLP（含 dropout + max-norm 钩子）
├── maxnorm.py             # max-norm 投影约束
├── dataset.py             # MNIST 加载 + 验证集划分
├── train.py               # 训练循环（单实验）
├── run_table2.py          # 跑全部 7 个实验并生成汇总表/图
└── plot.py                # 画训练曲线
```

## 使用

```bash
pip install -r requirements.txt

# 跑单个实验（比如第 7 行：2 层 8192 ReLU + dropout + max-norm）
python train.py --config configs/table2.yaml --exp exp7

# 默认运行：exp1 + exp2 + exp4 + exp6（全部 1M updates，对应论文 1.60/1.35/1.06/1.01）
# 生成 results/table2_reproduced.csv 和 results/table2_curves.png
python run_table2.py

# 跑全部 7 个实验（含 exp3 / exp5 / exp7）
python run_table2.py --all

# 或只跑指定实验
python run_table2.py --only exp1 exp4 exp6
```

> 默认只跑 exp1 / exp2 / exp4 / exp6 四个实验（全部按论文设定跑满 1M updates，对应论文 error 1.60 / 1.35 / 1.06 / 1.01）。`exp3` / `exp5` / `exp7` 仍保留在 `configs/table2.yaml` 中，可通过 `--only` 指定或 `--all` 一起运行。

### 快速冒烟测试（确认环境 OK，~1 分钟）

用很小的 update 数跑一遍，验证整条 pipeline 没问题：

```bash
python run_table2.py --only exp1 exp4 --n_updates 2000 --eval_every 500
```

跑通后，再去掉 `--n_updates` 用论文设定的 1M updates 正式训练。

### 单个实验调超参（论文 B.1 的两阶段流程）

```bash
# 阶段 1：用 50k 训练 + 10k 验证调超参
python train.py --exp exp4 --mode tune --n_updates 100000
# 阶段 2：固定超参后，合并验证集，跑满 1M updates
python train.py --exp exp4 --mode final --n_updates 1000000
```

## 重要说明

- **1M weight updates** 在 8192 单元的网络上 GPU 也要跑数小时。`configs/table2.yaml` 里每个实验都可用 `n_updates` 字段覆盖，方便先用小值调试。
- 论文用 retain probability `p`，PyTorch `nn.Dropout` 用 drop probability，代码里已自动换算（`drop = 1 - p`）。
- Max-norm 在每个 `optimizer.step()` 之后对每个隐藏单元的 incoming weight 行向量做 L2 投影。
