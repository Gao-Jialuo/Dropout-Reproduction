#!/usr/bin/env python3
"""
Enhanced Dropout reproduction for reporting.
Collects multiple seeds, different dropout rates, and training curves.
"""

import os
import re
import time
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")


class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, dropout_p=0.0):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout_p) if dropout_p > 0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb).argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return 100.0 * (1.0 - correct / total)


def train_one(model, train_loader, test_loader, epochs=30, lr=0.05):
    model = model.to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    history = {"train_error": [], "test_error": []}

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

        if epoch % 5 == 0 or epoch == epochs:
            tr_err = evaluate(model, train_loader)
            te_err = evaluate(model, test_loader)
            history["train_error"].append((epoch, tr_err))
            history["test_error"].append((epoch, te_err))

    final_test = evaluate(model, test_loader)
    return final_test, history


# ---------------------------------------------------------------------------
# Reuters
# ---------------------------------------------------------------------------
def parse_reuters_sgml(reuters_dir):
    docs, labels = [], []
    sgm_files = sorted(Path(reuters_dir).glob("reut2-*.sgm"))
    if not sgm_files:
        raise FileNotFoundError(f"No reut2-*.sgm files in {reuters_dir}")

    for sgm_path in sgm_files:
        with open(sgm_path, "r", encoding="latin-1", errors="ignore") as f:
            content = f.read()
        articles = re.split(r"<REUTERS\b", content)[1:]
        for article in articles:
            topics_match = re.search(r"<TOPICS>(.*?)</TOPICS>", article, re.DOTALL)
            if not topics_match:
                continue
            topics = re.findall(r"<D>(.*?)</D>", topics_match.group(1))
            if not topics:
                continue
            label = topics[0].strip()

            body_match = re.search(r"<BODY>(.*?)</BODY>", article, re.DOTALL)
            text = body_match.group(1) if body_match else ""
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) < 20:
                continue
            docs.append(text)
            labels.append(label)
    return docs, labels


def run_reuters_experiment(reuters_dir, seeds=3):
    print("\n" + "="*70)
    print("EXPERIMENT 1: Reuters-21578 (enhanced)")
    print("="*70)

    docs, labels = parse_reuters_sgml(reuters_dir)
    cnt = Counter(labels)
    keep = {c for c, n in cnt.items() if n >= 30}
    filtered = [(d, l) for d, l in zip(docs, labels) if l in keep]
    docs, labels = zip(*filtered)

    le = LabelEncoder()
    y = le.fit_transform(labels)
    num_classes = len(le.classes_)
    print(f"Documents: {len(docs)} | Classes: {num_classes}")

    vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
    X = vectorizer.fit_transform(docs).toarray().astype(np.float32)

    results = {}
    dropout_rates = [0.0, 0.3, 0.5, 0.7]

    for p in dropout_rates:
        errors = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=seed, stratify=y
            )
            train_loader = DataLoader(
                TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                batch_size=64, shuffle=True
            )
            test_loader = DataLoader(
                TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)),
                batch_size=128
            )

            model = SimpleMLP(X.shape[1], 256, num_classes, dropout_p=p)
            err, _ = train_one(model, train_loader, test_loader, epochs=25, lr=0.05)
            errors.append(err)
            print(f"  p={p:.1f}  seed={seed}  test error = {err:.2f}%")

        mean = np.mean(errors)
        std = np.std(errors)
        results[p] = (mean, std)
        print(f"  >>> p={p:.1f}  mean={mean:.2f}%  ± {std:.2f}\n")

    return results


# ---------------------------------------------------------------------------
# Free Spoken Digits
# ---------------------------------------------------------------------------
def run_digits_experiment(digits_root, seeds=3):
    print("\n" + "="*70)
    print("EXPERIMENT 2: Free Spoken Digit Dataset (enhanced)")
    print("="*70)

    if not LIBROSA_AVAILABLE:
        print("librosa missing – skipping")
        return {}

    recordings = Path(digits_root) / "recordings"
    if not recordings.is_dir():
        recordings = Path(digits_root)

    X_list, y_list = [], []
    for wav_path in recordings.glob("*.wav"):
        parts = wav_path.stem.split("_")
        if len(parts) < 2:
            continue
        speaker = parts[1]
        try:
            y, sr = librosa.load(str(wav_path), sr=8000)
            # suppress the n_fft warning by using smaller n_fft for short files
            n_fft = 512 if len(y) < 2048 else 2048
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=n_fft)
            feat = mfcc.mean(axis=1)
            X_list.append(feat)
            y_list.append(speaker)
        except Exception:
            continue

    X = np.stack(X_list).astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(y_list)
    num_classes = len(le.classes_)
    print(f"Utterances: {len(X)} | Speakers: {num_classes}")

    results = {}
    dropout_rates = [0.0, 0.3, 0.5, 0.7]

    for p in dropout_rates:
        errors = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.25, random_state=seed, stratify=y
            )
            mean = X_tr.mean(0, keepdims=True)
            std = X_tr.std(0, keepdims=True) + 1e-6
            X_tr = (X_tr - mean) / std
            X_te = (X_te - mean) / std

            train_loader = DataLoader(
                TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                batch_size=32, shuffle=True
            )
            test_loader = DataLoader(
                TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)),
                batch_size=64
            )

            model = SimpleMLP(X.shape[1], 512, num_classes, dropout_p=p)
            err, _ = train_one(model, train_loader, test_loader, epochs=40, lr=0.05)
            errors.append(err)
            print(f"  p={p:.1f}  seed={seed}  test error = {err:.2f}%")

        mean = np.mean(errors)
        std = np.std(errors)
        results[p] = (mean, std)
        print(f"  >>> p={p:.1f}  mean={mean:.2f}%  ± {std:.2f}\n")

    return results


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuters_dir", default="reuters21578")
    parser.add_argument("--digits_dir", default="free-spoken-digit-dataset")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    t0 = time.time()

    reuters_res = {}
    digits_res = {}

    if os.path.isdir(args.reuters_dir):
        reuters_res = run_reuters_experiment(args.reuters_dir, seeds=args.seeds)
    else:
        print(f"Reuters folder not found: {args.reuters_dir}")

    if os.path.isdir(args.digits_dir):
        digits_res = run_digits_experiment(args.digits_dir, seeds=args.seeds)
    else:
        print(f"Digits folder not found: {args.digits_dir}")

    # Final summary tables
    print("\n" + "="*70)
    print("FINAL SUMMARY TABLES (for the report)")
    print("="*70)

    print("\n### Reuters-21578 (Text Classification)")
    print("| Dropout p | Test Error % (mean ± std) |")
    print("|-----------|---------------------------|")
    for p, (m, s) in sorted(reuters_res.items()):
        print(f"| {p:.1f}       | {m:.2f} ± {s:.2f}               |")

    print("\n### Free Spoken Digit – Speaker Classification")
    print("| Dropout p | Test Error % (mean ± std) |")
    print("|-----------|---------------------------|")
    for p, (m, s) in sorted(digits_res.items()):
        print(f"| {p:.1f}       | {m:.2f} ± {s:.2f}               |")

    print(f"\nTotal time: {(time.time()-t0)/60:.1f} minutes")