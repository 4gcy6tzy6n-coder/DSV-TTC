"""Shared utilities: feature loading, stream orders, metrics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FEATURE_ROOT = Path(__file__).resolve().parents[1] / "features"
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"

ALL_DATASETS = ["caltech101", "dtd", "eurosat", "fgvc", "flowers102", "food101",
                "imagenet", "oxfordiiitpet", "stanfordcars", "sun397", "ucf101"]
DEV_DATASETS = ["dtd", "eurosat", "oxfordiiitpet", "flowers102"]
HOLDOUT_DATASETS = ["caltech101", "fgvc", "food101", "imagenet", "stanfordcars",
                    "sun397", "ucf101"]


def load_safetensors(path: Path, key: str) -> np.ndarray:
    from safetensors.torch import load_file
    return load_file(path)[key].float().numpy()


def load_dataset(dataset: str, backbone: str = "ViT-B16"):
    d = FEATURE_ROOT / "zeroshot" / backbone / dataset
    feats = load_safetensors(d / "test_f.safetensors", "test_f")
    labels = load_safetensors(d / "test_l.safetensors", "test_l").astype(np.int64)
    weights = load_safetensors(d / "text_weights_cupl.safetensors", "text_weights_cupl")
    return feats, labels, weights


def stream_order(n: int, seed: int) -> np.ndarray:
    """Same permutation as upstream evaluator.run_one (np.random.seed + permutation)."""
    np.random.seed(seed)
    return np.random.permutation(n)


def accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    return float((preds == labels).mean() * 100.0)


def paired_bootstrap_delta(preds_a, preds_b, labels, n_boot=2000, seed=0):
    """Paired bootstrap 95% CI of accuracy(a) - accuracy(b) over samples."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    correct_a = (preds_a == labels).astype(np.float64)
    correct_b = (preds_b == labels).astype(np.float64)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = (correct_a[idx].mean() - correct_b[idx].mean()) * 100
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
