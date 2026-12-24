"""Datasets: MNIST (official split) and scikit-learn digits (8x8, bundled, offline)."""
import os
import tempfile
import urllib.request

import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def _read_npz(path):
    d = np.load(path)
    return (d["x_train"].reshape(-1, 784).astype(np.uint8), d["y_train"].astype(int),
            d["x_test"].reshape(-1, 784).astype(np.uint8), d["y_test"].astype(int))


def load_mnist(path=None, data_dir="data", download=True):
    """Look for an existing archive, then (optionally) download the Keras mnist.npz."""
    candidates = [path] if path else [os.path.join(data_dir, "mnist.npz"),
                                      os.path.join(tempfile.gettempdir(), "mnist_pc_simple", "mnist.npz")]
    for c in candidates:
        if c and os.path.exists(c):
            return _read_npz(c)
    if not download:
        raise FileNotFoundError(f"MNIST archive not found in {candidates}")
    dest = path or os.path.join(data_dir, "mnist.npz")
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    urllib.request.urlretrieve(MNIST_URL, dest)
    return _read_npz(dest)


def load_digits_dataset(seed=0):
    try:
        from sklearn.datasets import load_digits
    except ImportError as e:  # pragma: no cover
        raise ImportError("dataset 'digits' needs scikit-learn: pip install scikit-learn") from e
    d = load_digits()
    X = np.round(d.data / 16.0 * 255).astype(np.uint8)
    y = d.target.astype(int)
    perm = np.random.default_rng(seed).permutation(len(X))
    cut = int(0.7 * len(X))
    tr, te = perm[:cut], perm[cut:]
    return X[tr], y[tr], X[te], y[te]


def load_dataset(name, mnist_path=None):
    """Return dict with uint8 images in [0, 255] (rows), labels, and the image side."""
    if name == "mnist":
        xtr, ytr, xte, yte = load_mnist(mnist_path)
        side = 28
    elif name == "digits":
        xtr, ytr, xte, yte = load_digits_dataset()
        side = 8
    else:
        raise ValueError("dataset must be 'digits' or 'mnist'")
    return {"x_train": xtr, "y_train": ytr, "x_test": xte, "y_test": yte, "side": side, "name": name}


def binarize(x, threshold=127):
    """Pixels above threshold -> +1, else -1."""
    return np.where(np.asarray(x) > threshold, 1.0, -1.0)


def to_bipolar_gray(x):
    """Scale 0..255 to [-1, 1]."""
    return 2.0 * np.asarray(x, float) / 255.0 - 1.0
