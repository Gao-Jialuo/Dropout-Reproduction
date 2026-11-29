import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import SVHN
from torchvision.datasets.utils import check_integrity, download_url


COUNTS = {"train": 73_257, "extra": 531_131, "test": 26_032}
VALIDATION = {"train": 400, "extra": 200}
MIRROR = "https://cseweb.ucsd.edu/~weijian/static/datasets/svhn/"
SPLIT_SEED = 2026


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def download(root, splits):
    root.mkdir(parents=True, exist_ok=True)
    for split in splits:
        original, name, md5 = SVHN.split_list[split]
        if check_integrity(root / name, md5):
            print(f"Verified cached {name} against Torchvision MD5 {md5}", flush=True)
            continue
        for url in (original, MIRROR + name):
            try:
                download_url(url, str(root), name, md5)
                print(f"Verified {name} against Torchvision MD5 {md5}", flush=True)
                break
            except (OSError, RuntimeError) as error:
                print(f"{url}: {error}", flush=True)
        else:
            raise RuntimeError(f"Unable to download a verified copy of {name}")


def load(root, split):
    dataset = SVHN(str(root), split=split, download=False)
    if dataset.data.shape != (COUNTS[split], 3, 32, 32):
        raise ValueError(f"Unexpected {split} image shape: {dataset.data.shape}")
    if dataset.labels.min() != 0 or dataset.labels.max() != 9:
        raise ValueError(f"Unexpected labels in {split}")
    return dataset


def strata(labels, size, rng):
    return np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == digit), size, replace=False)
        for digit in range(10)
    ]))


def hist(labels):
    return np.bincount(labels, minlength=10).tolist()


def pack(dataset):
    images = torch.from_numpy(np.ascontiguousarray(dataset.data.transpose(0, 2, 3, 1)))
    labels = torch.from_numpy(dataset.labels)
    return images, labels


def subsets(root, smoke):
    """Return pooled uint8 images, labels, indices, and training-only statistics."""
    start = time.perf_counter()
    splits = ("train",) if smoke else ("train", "extra")
    metadata_path = root / "split.json"
    index_path = root / "split.npz"
    rng = np.random.default_rng(SPLIT_SEED)
    ranges = {"train": [], "val": []}
    arrays = {}
    counts = {}
    image_parts, label_parts = [], []
    offset = 0
    total = np.zeros(3, dtype=np.float64)
    squared = np.zeros(3, dtype=np.float64)

    for name in splits:
        dataset = load(root, name)
        val = strata(dataset.labels, VALIDATION[name], rng)
        train = np.setdiff1d(np.arange(len(dataset)), val, assume_unique=True)
        if (np.intersect1d(train, val).size or len(train) + len(val) != len(dataset)
                or hist(dataset.labels[val]) != [VALIDATION[name]] * 10):
            raise ValueError(f"Invalid stratified partition for {name}")
        if smoke:
            train = rng.choice(train, 1024, replace=False)
            val = rng.choice(val, 256, replace=False)
            subset = np.concatenate((train, val))
            dataset.data = dataset.data[subset]
            dataset.labels = dataset.labels[subset]
            train, val = np.arange(1024), np.arange(1024, len(subset))
        images, labels = pack(dataset)
        del dataset
        labels_np = labels.numpy()
        counts[name] = {"train": hist(labels_np[train]), "val": hist(labels_np[val])}
        arrays[f"{name}_train"], arrays[f"{name}_val"] = train, val
        ranges["train"].append(train + offset)
        ranges["val"].append(val + offset)
        offset += len(labels)
        image_parts.append(images)
        label_parts.append(labels)
        if smoke or not (metadata_path.exists() and index_path.exists()):
            pixels = images.numpy()
            for start_row in range(0, len(train), 2048):
                values = pixels[train[start_row:start_row + 2048]].astype(np.float64)
                total += values.sum(axis=(0, 1, 2))
                np.square(values, out=values)
                squared += values.sum(axis=(0, 1, 2))

    indices = {name: np.concatenate(parts) for name, parts in ranges.items()}
    split_hash = hashlib.sha256()
    for name, array in arrays.items():
        split_hash.update(name.encode("ascii"))
        split_hash.update(array.astype("<i8").tobytes())
    signature = {
        "seed": SPLIT_SEED,
        "index_sha256": split_hash.hexdigest(),
        "strata": counts,
        "train_samples": len(indices["train"]),
        "val_samples": len(indices["val"]),
        "value_scale": "uint8 0..255",
    }
    if not smoke and (len(indices["train"]), len(indices["val"])) != (598_388, 6000):
        raise ValueError("Unexpected pooled SVHN split sizes")
    if not smoke and metadata_path.exists() and index_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata[key] != value for key, value in signature.items()):
            raise ValueError("Saved split metadata differs from current data")
        with np.load(index_path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                not np.array_equal(saved[key], value) for key, value in arrays.items()
            ):
                raise ValueError("Saved stratified indices differ from current data")
    else:
        n_pixels = len(indices["train"]) * 32 * 32
        mean = total / n_pixels
        std = np.sqrt(squared / n_pixels - mean ** 2)
        metadata = {**signature, "mean": mean.tolist(), "std": std.tolist()}
        if not smoke:
            temp = index_path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **arrays)
            temp.replace(index_path)
            atomic_json(metadata_path, metadata)
    print(f"Data ready in {time.perf_counter() - start:.1f}s: {signature}", flush=True)
    return torch.cat(image_parts), torch.cat(label_parts), indices, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--splits", nargs="+", choices=COUNTS, default=list(COUNTS))
    args = parser.parse_args()
    download(args.data, args.splits)
