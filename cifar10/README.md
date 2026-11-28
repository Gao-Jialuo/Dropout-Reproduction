# CIFAR-10 — Dropout Reproduction (Srivastava et al., JMLR 2014)
PyTorch code for **Table 4** on CIFAR-10: convolutional network with Dropout (Appendix B.2), optional **GCN + ZCA** preprocessing (Appendix B.3). Reimplemented from the paper and http://www.cs.toronto.edu/~nitish/dropout/cifar10.pbtxt (not the original cuda-convnet release).
## Requirements
- Python **3.12** recommended
- NVIDIA GPU for full 200-epoch training
- See `requirements.txt`
## Setup
```bash
cd cifar10
python -m venv .venv

Windows:

.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

Linux:

source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

Quick test

python smoke_test.py
python train.py --smoke_test

Main runs (200 epochs, from cifar10/)
CIFAR-10 downloads to ./data. First GCN+ZCA run may take extra time for ZCA / precompute.

GCN + ZCA, Dropout all layers (Table 4):

python train.py --config configs/cifar10_paper.yaml --device cuda --data-dir ./data

GCN + ZCA, Dropout on FC only:

python train.py --config configs/cifar10_paper_fc_dropout_only.yaml --device cuda --data-dir ./data

Normalize, all-layer Dropout:

python train.py --config configs/cifar10_baseline_normalize.yaml --device cuda --data-dir ./data

Normalize, FC-only Dropout:

python train.py --config configs/cifar10_fc_dropout_only.yaml --device cuda --data-dir ./data

Normalize, no Dropout:

python train.py --config configs/cifar10_baseline_normalize.yaml --device cuda --data-dir ./data --no-dropout

Paper reference errors (Table 4, CIFAR-10, GCN+ZCA)
All-layer Dropout: 12.61%
FC-only Dropout: 14.32%

Files
train.py — training (SGD, inverse LR, max-norm)
models.py — network + Dropout
preprocess_gcn_zca.py — GCN + ZCA
configs/*.yaml — hyperparameters
