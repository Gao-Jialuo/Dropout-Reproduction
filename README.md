# Dropout Reproduction
COMP3314 Group 18. Partial PyTorch reproduction of Srivastava et al.,
*Dropout: A Simple Way to Prevent Neural Networks from Overfitting*
([JMLR 2014](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf)).
Each directory is one experiment. Setup, commands, and saved outputs are in that directory's README.
| Directory | Paper target | What is in the folder |
|---|---|---|
| [`mnist/`](mnist/) | Section 6.1.1, Table 2 | Permutation-invariant fully connected nets. Default run is rows 1, 2, 4, and 6 (1M updates). Numbers and figures are in `mnist/results/`. |
| [`svhn/`](svhn/) | Section 6.1.2, Table 3, Appendix B.2 | CNN with no dropout, FC-only dropout, and all-layer dropout. |
| [`cifar10/`](cifar10/) | Section 6.1.3, Table 4, Appendix B.2 | Same CNN. GCN+ZCA and plain normalization, with all-layer, FC-only, and no dropout. 200-epoch logs are in `cifar10/logs/`. |
| [`Spoken+Reuters/`](Spoken+Reuters/) | Sections 6.2 and 6.3, on public substitutes | Not TIMIT and not Reuters-RCV1. Speaker identification on the Free Spoken Digit Dataset, and topic classification on Reuters-21578. |
## Test error in our runs (%)
| Setting | Paper | Ours |
|---|---:|---:|
| MNIST, logistic, no dropout (Table 2) | 1.60 | 1.87 final / 1.71 best |
| MNIST, logistic dropout | 1.35 | 1.01 / 0.96 |
| MNIST, ReLU + dropout + max-norm, 3×1024 | 1.06 | 1.01 / 0.94 |
| MNIST, ReLU + dropout + max-norm, 2×4096 | 1.01 | 1.13 / 0.91 |
| SVHN, no dropout (Table 3) | 3.95 | 3.33 (20 epochs) |
| SVHN, FC only | 3.02 | 3.42 (20 epochs) |
| SVHN, all layers | 2.55 | 3.10 (20 epochs), 2.82 (30 epochs) |
| CIFAR-10, FC only, GCN+ZCA (Table 4) | 14.32 | 18.16 |
| CIFAR-10, all layers, GCN+ZCA | 12.61 | 15.28 |
| Free Spoken Digit, drop rate 0 / 0.3 | — | 0.93 ± 0.11 / 0.93 ± 0.11 |
| Reuters-21578, drop rate 0 / 0.3 | — | 8.51 ± 0.11 / 8.47 ± 0.19 |
Speech and text use a drop probability. In the MNIST code, `p` is the paper's retain probability and is converted with `drop = 1 - p`.
Full schedules for MNIST, SVHN, and CIFAR-10 need a GPU. From `Spoken+Reuters/`, unzip the two archives, then:
```bash
python "Spoken+Reuters.py"
