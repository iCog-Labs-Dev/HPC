"""Datasets, binarization, class-balanced batching, and XOR/parity generators.

Never downloads at import time or during unit tests.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def cache_dir() -> Path:
    """Return cache directory from ``HOPFIELD_JAX_CACHE`` or ``~/.cache/hopfield_jax``."""
    env = os.environ.get("HOPFIELD_JAX_CACHE")
    p = Path(env) if env else Path.home() / ".cache" / "hopfield_jax"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_mnist(
    root: str | Path | None = None,
    n_train: int | None = None,
    n_test: int | None = None,
    allow_download: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST as ``(x_train, y_train, x_test, y_test)`` with ``x`` in ``[0, 1]`` float32.

    Search order:
    1. ``root`` or ``HOPFIELD_JAX_DATA`` containing ``mnist.npz``.
    2. ``sklearn.datasets.fetch_openml("mnist_784")`` if ``allow_download=True``.
    3. Raise ``FileNotFoundError`` with setup instructions.
    """
    search_root = Path(root) if root is not None else (
        Path(os.environ["HOPFIELD_JAX_DATA"]) if "HOPFIELD_JAX_DATA" in os.environ else cache_dir()
    )
    npz_path = search_root / "mnist.npz"
    if npz_path.exists():
        with np.load(npz_path) as d:
            x_tr = d["x_train"].astype(np.float32)
            y_tr = d["y_train"].astype(np.int32)
            x_te = d["x_test"].astype(np.float32)
            y_te = d["y_test"].astype(np.int32)
            if x_tr.max() > 1.0:
                x_tr /= 255.0
                x_te /= 255.0
            x_tr = x_tr.reshape(len(x_tr), -1)
            x_te = x_te.reshape(len(x_te), -1)
    elif allow_download:
        try:
            from sklearn.datasets import fetch_openml

            mnist = fetch_openml("mnist_784", version=1, as_frame=False, data_home=str(search_root))
            X = mnist.data.astype(np.float32) / 255.0
            y = mnist.target.astype(np.int32)
            x_tr, y_tr = X[:60000], y[:60000]
            x_te, y_te = X[60000:], y[60000:]
            search_root.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(npz_path, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
        except Exception as exc:
            raise FileNotFoundError(
                f"MNIST not found at {npz_path} and download failed ({exc}). "
                "Place mnist.npz in HOPFIELD_JAX_DATA or pass allow_synthetic=True."
            ) from exc
    else:
        raise FileNotFoundError(
            f"MNIST not found at {npz_path}. Place mnist.npz in HOPFIELD_JAX_DATA "
            "or enable allow_download=True."
        )

    if n_train is not None:
        x_tr, y_tr = x_tr[:n_train], y_tr[:n_train]
    if n_test is not None:
        x_te, y_te = x_te[:n_test], y_te[:n_test]
    return x_tr, y_tr, x_te, y_te


def synthetic_digits(
    key: jax.Array, n_per_class: int = 50, noise: float = 0.15, n_classes: int = 10, dim: int = 784
) -> tuple[jax.Array, jax.Array]:
    """Deterministic synthetic digit dataset ``(x in [0, 1], y int32)`` for tests/quick mode."""
    k_proto, k_noise = jax.random.split(key)
    protos = jax.random.bernoulli(k_proto, 0.5, shape=(n_classes, dim)).astype(jnp.float32)
    labels = jnp.repeat(jnp.arange(n_classes, dtype=jnp.int32), n_per_class)
    base = protos[labels]
    flips = jax.random.bernoulli(k_noise, noise, shape=base.shape)
    x = jnp.where(flips, 1.0 - base, base)
    return x, labels


def binarize(x: jax.Array | np.ndarray, thresh: float = 0.5) -> jax.Array:
    """Binarize pixel array to +/-1 (``+1`` if ``x > thresh``)."""
    arr = jnp.asarray(x)
    return jnp.where(arr > thresh, 1.0, -1.0).astype(arr.dtype)


def to_pm1_labels(y: jax.Array | np.ndarray, n_classes: int = 10) -> jax.Array:
    """Convert integer labels ``(B,)`` to one-vs-rest ``{-1, +1}`` matrix ``(B, n_classes)``."""
    y_arr = jnp.asarray(y, dtype=jnp.int32)
    oh = jax.nn.one_hot(y_arr, n_classes)
    return 2.0 * oh - 1.0


def class_balanced_batches(
    key: jax.Array, y: np.ndarray | jax.Array, per_class: int, n_batches: int, n_classes: int = 10
) -> np.ndarray:
    """Sample ``(n_batches, n_classes * per_class)`` index batches balanced across classes (D10)."""
    y_np = np.asarray(y, dtype=np.int32)
    seed = int(jax.random.randint(key, (), 0, 2**31 - 1))
    rng = np.random.default_rng(seed)
    class_indices = [np.where(y_np == c)[0] for c in range(n_classes)]
    batches = np.empty((n_batches, n_classes * per_class), dtype=np.int32)
    for b in range(n_batches):
        chosen = [
            rng.choice(idx, size=per_class, replace=(len(idx) < per_class))
            for idx in class_indices
        ]
        batch = np.concatenate(chosen)
        rng.shuffle(batch)
        batches[b] = batch
    return batches


def prototypes_from_labels(
    x: jax.Array | np.ndarray, y: jax.Array | np.ndarray, n_classes: int = 10
) -> jax.Array:
    """Compute class mean images of shape ``(n_classes, N)``."""
    x_arr = jnp.asarray(x)
    y_arr = jnp.asarray(y, dtype=jnp.int32)
    protos = []
    for c in range(n_classes):
        mask = (y_arr == c)[:, None]
        denom = jnp.maximum(jnp.sum(mask), 1)
        protos.append(jnp.sum(x_arr * mask, axis=0) / denom)
    return jnp.stack(protos, axis=0)


def xor_dataset(dtype: jnp.dtype = jnp.float64) -> jax.Array:
    """Return the four +/-1 XOR memory triples ``(x, y, z = -x*y)``."""
    return jnp.array(
        [[-1.0, -1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]],
        dtype=dtype,
    )


def parity_dataset(m: int, dtype: jnp.dtype = jnp.float64) -> jax.Array:
    """Return all ``2^m`` rows ``(x_1..x_m, z = -prod x)`` as +/-1 memories."""
    rows = []
    for bits in itertools.product((-1.0, 1.0), repeat=int(m)):
        prod = 1.0
        for b in bits:
            prod *= b
        rows.append((*bits, -prod))
    return jnp.array(rows, dtype=dtype)