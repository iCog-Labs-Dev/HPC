"""Benchmark B-CLS (trained & untrained classification) and NATIVE continuous JKU reference.

PyTorch and official ``hflayers.HopfieldLayer`` are imported lazily so the core
torch-free test suite stays green. Cross-framework trained comparisons are marked
indicative (Section 6.5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.data import (
    binarize,
    stratified_sample,
    to_pm1_labels,
)
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.compare.images import _get_image_data
from hopfield_jax.experiments.run import ExperimentResult
from hopfield_jax.models.hopfield_2016_train import train as train_dam
from hopfield_jax.models.hopfield_2017 import ExpDenseAM
from hopfield_jax.models.hopfield_jku import JKUHopfield, _hflayers_mixture_np


def _l2_1nn_error(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> float:
    sq_te = np.sum(x_te * x_te, axis=1, keepdims=True)
    sq_tr = np.sum(x_tr * x_tr, axis=1, keepdims=True).T
    dists = sq_te + sq_tr - 2.0 * (x_te @ x_tr.T)
    preds = y_tr[np.argmin(dists, axis=1)]
    return float(np.mean(preds != y_te) * 100.0)


def _train_jku_hopfield_layer(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    K: int,
    epochs: int,
    seed: int,
) -> dict[str, Any] | None:
    """Train official ``hflayers.HopfieldLayer`` + linear head (indicative cross-framework track)."""
    try:
        import torch
        from hflayers import HopfieldLayer
        from torch import nn
        from torch.nn import functional as F
    except ModuleNotFoundError:
        return None

    torch.manual_seed(int(seed))
    D = x_tr.shape[1]
    n_classes = int(max(y_tr.max(), y_te.max()) + 1)
    lookup = HopfieldLayer(input_size=D, quantity=int(K))
    head = nn.Linear(D, n_classes)
    opt = torch.optim.Adam(list(lookup.parameters()) + list(head.parameters()), lr=1e-3)

    X_t = torch.as_tensor(x_tr, dtype=torch.float32)
    y_t = torch.as_tensor(y_tr, dtype=torch.long)
    X_e = torch.as_tensor(x_te, dtype=torch.float32)
    y_e = torch.as_tensor(y_te, dtype=torch.long)
    bs = min(128, len(X_t))

    for _ in range(int(epochs)):
        perm = torch.randperm(len(X_t))
        for start in range(0, len(X_t), bs):
            idx = perm[start : start + bs]
            xb, yb = X_t[idx], y_t[idx]
            opt.zero_grad(set_to_none=True)
            h = lookup(xb.unsqueeze(0)).squeeze(0)
            loss = F.cross_entropy(head(h), yb)
            loss.backward()
            opt.step()

    with torch.no_grad():
        h_e = lookup(X_e.unsqueeze(0)).squeeze(0)
        preds = head(h_e).argmax(dim=-1)
        err = float((preds != y_e).float().mean().item() * 100.0)
    n_params = sum(p.numel() for p in list(lookup.parameters()) + list(head.parameters()))
    return {"test_error": err, "n_params": int(n_params)}


def b_cls_benchmark(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    """Benchmark B-CLS: 1-NN, untrained 2017 label completion, trained 2016, and official HopfieldLayer."""
    timer = Timer()
    with timer:
        x_tr, y_tr, x_te, y_te, is_syn, meta = _get_image_data(cfg, mode)
        K_store = 100 if mode == "quick" else 2000
        epochs = 8 if mode == "quick" else 20
        rows = []

        # 1) 1-NN reference
        rows.append({
            "model": "1NN_L2",
            "regime": "reference",
            "test_error": _l2_1nn_error(x_tr, y_tr, x_te, y_te),
            "n_params": int(x_tr.size),
            "indicative": False,
            "synthetic": is_syn,
        })

        # 2) Untrained 2017 via label completion on stored labelled images
        idx = stratified_sample(0, y_tr, min(K_store, len(x_tr)))
        imgs_tr = binarize(x_tr[idx], thresh=0.5).astype(jnp.float32)
        lbls_tr = to_pm1_labels(y_tr[idx], n_classes=10).astype(jnp.float32)
        pats = jnp.concatenate([imgs_tr, lbls_tr], axis=1)
        imgs_te = binarize(x_te[: min(100 if mode == "quick" else 1000, len(x_te))], thresh=0.5).astype(jnp.float32)
        y_te_sub = y_te[: len(imgs_te)]
        cues = jnp.concatenate([imgs_te, -jnp.ones((len(imgs_te), 10), dtype=jnp.float32)], axis=1)
        clamp = jnp.concatenate([jnp.ones((imgs_tr.shape[1],), dtype=jnp.bool_), jnp.zeros((10,), dtype=jnp.bool_)])
        m17 = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "parallel1"}})
        res17 = m17.recall(cues, make_key(0, 701), clamp=clamp)
        preds17 = np.asarray(jnp.argmax(res17.aux["mixture"][:, imgs_tr.shape[1] :], axis=-1))
        rows.append({
            "model": "dam17_label_completion",
            "regime": "untrained",
            "test_error": float(np.mean(preds17 != y_te_sub) * 100.0),
            "n_params": int(m17.n_params),
            "indicative": False,
            "synthetic": is_syn,
        })

        # 3) Trained 2016 DenseAM classifier (n=3)
        tcfg = {
            "model": {"name": "hopfield_2016", "energy": "rect", "n": 3, "classifier": {"form": "feedforward"}},
            "train": {
                "K": 60 if mode == "quick" else 2000,
                "epochs": epochs,
                "batch_per_class": 10 if (mode == "quick" or is_syn) else 100,
                "m_exponent": 2,
                "eval_every": max(1, epochs // 2),
                "T_i": 20.0 if is_syn else 300.0,
                "T_f": 10.0 if is_syn else 60.0,
                "lr0": 0.04,
            },
        }
        out16 = train_dam(make_key(0, 702), tcfg, (x_tr, y_tr, x_te, y_te))
        rows.append({
            "model": "hopfield_2016_train_n3",
            "regime": "trained_jax",
            "test_error": float(out16["history"]["test_error"][-1]),
            "n_params": int(out16["params"][0].size + out16["params"][1].size),
            "indicative": True,
            "synthetic": is_syn,
        })

        # 4) Official trainable hflayers.HopfieldLayer (if torch/hflayers installed)
        jku_res = _train_jku_hopfield_layer(x_tr, y_tr, x_te, y_te, K=min(60 if mode == "quick" else 200, len(x_tr)), epochs=epochs, seed=0)
        if jku_res is not None:
            rows.append({
                "model": "jku_hopfield_layer_official",
                "regime": "trained_pytorch",
                "test_error": jku_res["test_error"],
                "n_params": jku_res["n_params"],
                "indicative": True,
                "synthetic": is_syn,
            })

        save_result(out_dir / "data" / "b_cls_benchmark", {"rows": rows, "dataset_meta": meta})
    return ExperimentResult(id="b_cls_benchmark", tables={"b_cls": rows}, runtime_s=timer.elapsed)


def native_jku_reference(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    """NATIVE column: continuous [0,1] grayscale retrieval with official JKU layer (separate from binary ranking)."""
    timer = Timer()
    with timer:
        x_tr, y_tr, _, _, is_syn, meta = _get_image_data(cfg, mode)
        K = 50 if mode == "quick" else 1000
        n_q = min(30 if mode == "quick" else 200, K)
        idx = stratified_sample(0, y_tr, K)
        pats = x_tr[idx].astype(np.float64)
        rng = np.random.default_rng(0)
        rows = []
        for sigma in (0.1, 0.3):
            cues = np.clip(pats[:n_q] + rng.normal(0.0, sigma, size=pats[:n_q].shape), 0.0, 1.0)
            try:
                out = _hflayers_mixture_np(pats, cues, beta=20.0, update_steps_max=0, chunk_B=64, threads=2)
                mse = float(np.mean((out - pats[:n_q]) ** 2))
                rows.append({"regime": "NATIVE_JKU_only", "K": K, "gaussian_sigma": sigma, "mse": mse, "synthetic": is_syn})
            except ModuleNotFoundError:
                rows.append({"regime": "NATIVE_JKU_only", "K": K, "gaussian_sigma": sigma, "mse": float("nan"), "note": "jku_not_installed", "synthetic": is_syn})
        save_result(out_dir / "data" / "native_jku_reference", {"rows": rows, "dataset_meta": meta})
    return ExperimentResult(id="native_jku_reference", tables={"native_jku": rows}, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "b_cls_benchmark": b_cls_benchmark,
    "native_jku_reference": native_jku_reference,
}
