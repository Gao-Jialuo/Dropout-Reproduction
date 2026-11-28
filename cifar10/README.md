# CIFAR-10 — Dropout Reproduction (Srivastava et al., JMLR 2014)

PyTorch code for **Table 4** on CIFAR-10: convolutional network with Dropout (Appendix B.2), optional **GCN + ZCA** preprocessing (Appendix B.3). Reimplemented from the paper and http://www.cs.toronto.edu/~nitish/dropout/cifar10.pbtxt (not the original cuda-convnet release).

## Requirements

- Python 3.12 recommended
- NVIDIA GPU for full 200-epoch training
- See `requirements.txt`

## Setup

Change into this folder, then create a virtual environment:

```bash
cd cifar10
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**Linux:**

```bash
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Quick test

```bash
python smoke_test.py
python train.py --smoke_test
```

## Main runs (200 epochs)

Run all commands from the `cifar10/` directory. CIFAR-10 is saved under `./data/`. The first GCN+ZCA run may take extra time (ZCA fit + precompute).

**GCN + ZCA, all-layer Dropout (Table 4 main setting):**

```bash
python train.py --config configs/cifar10_paper.yaml --device cuda --data-dir ./data
```

**GCN + ZCA, FC-only Dropout:**

```bash
python train.py --config configs/cifar10_paper_fc_dropout_only.yaml --device cuda --data-dir ./data
```

**Normalize only, all-layer Dropout:**

```bash
python train.py --config configs/cifar10_baseline_normalize.yaml --device cuda --data-dir ./data
```

**Normalize only, FC-only Dropout:**

```bash
python train.py --config configs/cifar10_fc_dropout_only.yaml --device cuda --data-dir ./data
```

**Normalize only, no Dropout:**

```bash
python train.py --config configs/cifar10_baseline_normalize.yaml --device cuda --data-dir ./data --no-dropout
```

## Paper targets (Table 4, CIFAR-10, GCN+ZCA)

| Setting | Paper test error |
|---------|------------------|
| Dropout on all layers | 12.61% |
| Dropout on FC layers only | 14.32% |

## Code layout

| File | Role |
|------|------|
| `train.py` | Training loop (SGD, inverse LR, max-norm) |
| `models.py` | B.2 CNN + Dropout |
| `preprocess_gcn_zca.py` | GCN + ZCA preprocessing |
| `configs/*.yaml` | Hyperparameters and preprocessing mode |
| `smoke_test.py` | Quick environment check |
| `logs/` | Our 200-epoch logs (optional, for verification) |

## References

- Paper: http://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf
- Original CIFAR-10 model config: http://www.cs.toronto.edu/~nitish/dropout/cifar10.pbtxt
