# Dropout Paper Section 6.1.1 MNIST Reproduction

Reproduction of **Table 2** (permutation-invariant fully connected nets) from
Srivastava et al., 2014 — *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, Section 6.1.1.

## Paper setup (Section 6.1.1 + Appendix B.1)

- **Data**: MNIST (60k train / 10k test, 28×28). Hold out 10k training images for tuning, merge them back, train for **1,000,000 weight updates**, then evaluate on the test set.
- **Dropout retain probabilities**: `p=0.5` for hidden layers, `p=0.8` for the input layer.
- **Optimizer**: SGD with **momentum = 0.95**. The paper suggests dropout nets can use a larger learning rate than standard nets; we tune LR empirically (see `configs/table2.yaml`).
- **Max-norm**: `c = 2`, projecting each unit's incoming weight L2 norm after every step.
- **Activations**: Logistic (sigmoid) or ReLU.
- **Architecture**: fully connected only (permutation-invariant; no 2-D spatial structure).

## Table 2 rows

| # | Method | Unit | Architecture | Paper Error % |
|---|--------|------|--------------|---------------|
| 1 | Standard NN | Logistic | 2 layers, 800 | 1.60 |
| 2 | Dropout NN | Logistic | 3 layers, 1024 | 1.35 |
| 3 | Dropout NN | ReLU | 3 layers, 1024 | 1.25 |
| 4 | Dropout NN + max-norm | ReLU | 3 layers, 1024 | 1.06 |
| 5 | Dropout NN + max-norm | ReLU | 3 layers, 2048 | 1.04 |
| 6 | Dropout NN + max-norm | ReLU | 2 layers, 4096 | 1.01 |
| 7 | Dropout NN + max-norm | ReLU | 2 layers, 8192 | 0.95 |

We reproduce rows 1, 2, 4, and 6 by default. Results are in `results/`.

## Layout

```
mnist/
├── README.md
├── requirements.txt
├── configs/
│   └── table2.yaml
├── model.py
├── maxnorm.py
├── dataset.py
├── train.py
├── run_table2.py
├── plot.py
└── results/               # CSV, result JSON, figures
```

## Usage

```bash
pip install -r requirements.txt

# Default: exp1 + exp2 + exp4 + exp6 (1M updates each)
python run_table2.py

# All 7 experiments
python run_table2.py --all

# Selected experiments
python run_table2.py --only exp1 exp4 exp6
```

### Quick smoke test (~1 minute)

```bash
python run_table2.py --only exp1 exp4 --n_updates 2000 --eval_every 500
```

### Two-stage protocol (Appendix B.1)

```bash
# Stage 1: tune on 50k train + 10k val
python train.py --exp exp4_dropout_relu_maxnorm_1024 --mode tune --n_updates 100000

# Stage 2: final 1M-update run on full 60k
python train.py --exp exp4_dropout_relu_maxnorm_1024 --mode final --n_updates 1000000
```

## Notes

- Exact learning rates are not published in the paper. Following the “10–100× larger LR” tip literally (e.g. `lr=1.0`) diverged in our setup; final LRs after a short sweep are in `configs/table2.yaml` (0.1 / 0.05 / 0.01).
- The paper uses retain probability `p`; PyTorch `nn.Dropout` uses drop probability. The code converts with `drop = 1 - p`.
- Max-norm is applied after each `optimizer.step()` on each hidden unit's incoming weight row.
