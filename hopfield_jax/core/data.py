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


def load_dataset(
    name: str,
    root: str | Path | None = None,
    n_train: int | None = None,
    n_test: int | None = None,
    allow_download: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a prepared ``<name>.npz`` dataset as ``(x_train, y_train, x_test, y_test)``."""
    key = name.lower().strip()
    if key == "mnist":
        return load_mnist(root=root, n_train=n_train, n_test=n_test, allow_download=allow_download)
    search_root = Path(root) if root is not None else (
        Path(os.environ["HOPFIELD_JAX_DATA"]) if "HOPFIELD_JAX_DATA" in os.environ else cache_dir()
    )
    npz_path = search_root / f"{key}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Dataset {name!r} not found at {npz_path}. "
            f"Prepare {key}.npz in HOPFIELD_JAX_DATA before running."
        )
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
    if n_train is not None:
        x_tr, y_tr = x_tr[:n_train], y_tr[:n_train]
    if n_test is not None:
        x_te, y_te = x_te[:n_test], y_te[:n_test]
    return x_tr, y_tr, x_te, y_te


def stratified_sample(seed: int, y: np.ndarray | jax.Array, K: int) -> np.ndarray:
    """Return ``K`` deterministic, class-stratified indices without replacement (E2)."""
    y_np = np.asarray(y, dtype=np.int32)
    n_total = len(y_np)
    K_eff = min(int(K), n_total)
    if K_eff <= 0:
        return np.empty((0,), dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    classes = np.unique(y_np)
    n_cls = len(classes)
    per_cls = K_eff // n_cls
    chosen: list[np.ndarray] = []
    leftover: list[np.ndarray] = []
    for c in classes:
        idx = np.where(y_np == c)[0]
        perm = rng.permutation(idx)
        take = min(per_cls, len(perm))
        chosen.append(perm[:take])
        if take < len(perm):
            leftover.append(perm[take:])
    selected = np.concatenate(chosen) if chosen else np.empty((0,), dtype=np.int32)
    rem = K_eff - len(selected)
    if rem > 0 and leftover:
        pool = np.concatenate(leftover)
        extra = rng.choice(pool, size=min(rem, len(pool)), replace=False)
        selected = np.concatenate([selected, extra])
    rng.shuffle(selected)
    return selected.astype(np.int32)


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_prepared_dataset(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write ``<name>.npz`` and ``<name>.meta.json`` (SHA-256 and shapes)."""
    import json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = name.lower().strip()
    npz_path = out / f"{key}.npz"
    meta_path = out / f"{key}.meta.json"
    x_tr = np.asarray(x_train, dtype=np.float32)
    y_tr = np.asarray(y_train, dtype=np.int32)
    x_te = np.asarray(x_test, dtype=np.float32)
    y_te = np.asarray(y_test, dtype=np.int32)
    if x_tr.size and float(np.max(x_tr)) > 1.0:
        x_tr = x_tr / 255.0
        x_te = x_te / 255.0
    np.savez_compressed(npz_path, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    meta = {
        "name": key,
        "sha256": _sha256_file(npz_path),
        "x_train_shape": list(x_tr.shape),
        "y_train_shape": list(y_tr.shape),
        "x_test_shape": list(x_te.shape),
        "y_test_shape": list(y_te.shape),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return npz_path, meta_path


def dataset_meta(name: str, root: str | Path | None = None) -> dict[str, object]:
    """Return ``<name>.meta.json`` dict (computing SHA-256 on the fly if missing)."""
    import json

    key = name.lower().strip()
    search_root = Path(root) if root is not None else (
        Path(os.environ["HOPFIELD_JAX_DATA"]) if "HOPFIELD_JAX_DATA" in os.environ else cache_dir()
    )
    meta_path = search_root / f"{key}.meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    npz_path = search_root / f"{key}.npz"
    if npz_path.exists():
        return {"name": key, "sha256": _sha256_file(npz_path)}
    return {"name": key, "sha256": None}


def prepare_dataset(name: str, out_dir: str | Path) -> tuple[Path, Path]:
    """One-off dataset preparation into ``<out_dir>/<name>.npz`` + ``.meta.json``.

    Never called by unit tests or CI. Supports ``mnist``, ``fashion_mnist``, and ``cifar10``.
    """
    key = name.lower().strip()
    if key == "mnist":
        from sklearn.datasets import fetch_openml

        ds = fetch_openml("mnist_784", version=1, as_frame=False)
        X = ds.data.astype(np.float32) / 255.0
        y = ds.target.astype(np.int32)
        return save_prepared_dataset(key, X[:60000], y[:60000], X[60000:], y[60000:], out_dir)
    if key == "fashion_mnist":
        from sklearn.datasets import fetch_openml

        ds = fetch_openml("Fashion-MNIST", version=1, as_frame=False)
        X = ds.data.astype(np.float32) / 255.0
        y = ds.target.astype(np.int32)
        return save_prepared_dataset(key, X[:60000], y[:60000], X[60000:], y[60000:], out_dir)
    if key == "cifar10":
        import torchvision

        tr = torchvision.datasets.CIFAR10(root=str(out_dir), train=True, download=True)
        te = torchvision.datasets.CIFAR10(root=str(out_dir), train=False, download=True)
        x_tr = np.asarray(tr.data, dtype=np.float32) / 255.0
        y_tr = np.asarray(tr.targets, dtype=np.int32)
        x_te = np.asarray(te.data, dtype=np.float32) / 255.0
        y_te = np.asarray(te.targets, dtype=np.int32)
        return save_prepared_dataset(key, x_tr, y_tr, x_te, y_te, out_dir)
    raise ValueError(f"Unknown dataset {name!r}; expected 'mnist', 'fashion_mnist', or 'cifar10'")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare datasets for hopfield_jax.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare", help="Download and pack a dataset into .npz + .meta.json")
    p_prep.add_argument("name", choices=["mnist", "fashion_mnist", "cifar10"])
    p_prep.add_argument("--out", type=str, default=os.environ.get("HOPFIELD_JAX_DATA", str(cache_dir())))
    args = parser.parse_args()
    if args.cmd == "prepare":
        npz_p, meta_p = prepare_dataset(args.name, args.out)
        print(f"[hopfield_jax] Prepared {npz_p} and {meta_p}")


def encode_cifar10_grayscale(images: np.ndarray | jax.Array) -> jax.Array:
    """Encode RGB CIFAR-10 ``(B, 32, 32, 3)`` or ``(B, 3, 32, 32)`` to ``(B, 1024)`` +/-1 via per-image median."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.ndim == 4 and arr.shape[-1] == 3:
        gray = 0.2989 * arr[..., 0] + 0.5870 * arr[..., 1] + 0.1140 * arr[..., 2]
    else:
        gray = arr
    flat = gray.reshape(len(gray), -1)
    med = np.median(flat, axis=1, keepdims=True)
    return jnp.asarray(np.where(flat > med, 1.0, -1.0), dtype=jnp.float32)


def encode_cifar10_rgb3bit(
    images: np.ndarray | jax.Array, thresholds: tuple[float, float, float] = (0.25, 0.5, 0.75)
) -> jax.Array:
    """Encode RGB CIFAR-10 ``(B, 32, 32, 3)`` to ``(B, 9216)`` +/-1 using 3 per-channel thresholds."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    flat = arr.reshape(len(arr), -1)  # (B, 3072)
    planes = [np.where(flat > float(t), 1.0, -1.0).astype(np.float32) for t in thresholds]
    return jnp.asarray(np.concatenate(planes, axis=1), dtype=jnp.float32)
