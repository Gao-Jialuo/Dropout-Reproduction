# SVHN dropout reproduction

COMP3314 Group 18 | SVHN implementation by Haoxuan Li. We implemented a PyTorch CNN and training pipeline following Section 6.1.2 and Appendix B.2 of [Srivastava et al. (2014)](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf). The authors' [Deepnet configuration](https://www.cs.toronto.edu/~nitish/dropout/svhn.pbtxt) informed our convolutional learning rate. Data loading uses torchvision and SciPy.

## Run

Run these commands inside the svhn directory on Linux. Install a matching CUDA build of PyTorch and torchvision first. Full runs keep the image tensors on the GPU and use BF16.

```bash
python -m pip install -r requirements.txt
python data_svhn.py --data data
bash run_cloud.sh data runs/formal20 3314 20 bf16 128 0.001
python tune_all_layers.py --data data --out runs/all_layers30
```

The 20-epoch command runs all three placements. The 30-epoch command compares constant convolutional learning rates of 0.001 and 0.002 for all-layer dropout, selects by validation error, and tests the selected checkpoint. Each budget starts a separate training schedule. The data split uses seed 2026 with 598,388 training, 6,000 validation and 26,032 test images. Training uses seed 3314, SGD with momentum 0.95, max-norm 4 and a peak dense-layer learning rate of 0.02.

## Test classification error (%)

| Placement | Paper Table 3 | Group 18, 20 epochs | Group 18, 30 epochs |
|---|---:|---:|---:|
| No dropout | 3.95 | 3.33 | — |
| FC only | 3.02 | 3.42 | — |
| Input, convolutional and FC | 2.55 | 3.10 | 2.82 |

Group 18 values are transcribed from the course report. Each 20-epoch setting has one seed. The 30-epoch experiment covers all-layer dropout only. The training scripts write histories and per-run metrics locally. The tuning script writes its selection and test result to comparison.json.
