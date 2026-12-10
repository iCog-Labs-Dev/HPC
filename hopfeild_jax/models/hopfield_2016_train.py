"""MNIST classifier training for Dense Associative Memory (Krotov & Hopfield 2016, Appendix A)."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.data import class_balanced_batches, to_pm1_labels
from hopfield_jax.core.utils import config_hash, load_result, save_result
from hopfield_jax.models.hopfield_2016 import (
    _eval_F,
    classify_feedforward,
    classify_onestep,
)


def init_memories(
    key: jax.Array,
    K: int,
    Nv: int,
    Nc: int,
    mean: float = -0.3,
    std: float = 0.3,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Initialize ``(W_vis, W_cls)`` from ``N(mean, std)`` clipped to ``[-1, 1]`` (D9)."""
    k1, k2 = jax.random.split(key)
    W_vis = jnp.clip(mean + std * jax.random.normal(k1, (K, Nv), dtype=dtype), -1.0, 1.0)
    W_cls = jnp.clip(mean + std * jax.random.normal(k2, (K, Nc), dtype=dtype), -1.0, 1.0)
    return W_vis, W_cls


def forward(
    params: tuple[jax.Array, jax.Array],
    v: jax.Array,
    *,
    T: float | jax.Array,
    n: int,
    kind: str = "rect",
    form: str = "feedforward",
    eps: float = 1.0,
) -> jax.Array:
    """Compute classifier outputs ``(B, Nc)`` in ``(-1, 1)``."""
    W_vis, W_cls = params
    if form == "feedforward":
        return classify_feedforward(W_vis, W_cls, v, beta=1.0, kind=kind, n=n, T_scale=T)
    beta = 1.0 / (T ** n)
    return classify_onestep(W_vis, W_cls, v, beta=beta, kind=kind, n=n, eps=eps)


def loss(
    params: tuple[jax.Array, jax.Array],
    v: jax.Array,
    t: jax.Array,
    *,
    T: float | jax.Array,
    n: int,
    m_exponent: int = 2,
    kind: str = "rect",
    form: str = "feedforward",
    loss_type: str = "power",
    eps: float = 1.0,
) -> jax.Array:
    """Objective function Eq. 14 ``sum (c - t)^{2m}`` (or cross-entropy ablation)."""
    c = forward(params, v, T=T, n=n, kind=kind, form=form, eps=eps)
    if loss_type == "power":
        return jnp.sum((c - t) ** (2 * int(m_exponent)))
    if loss_type == "xent":
        logits = jnp.arctanh(jnp.clip(c, -1.0 + 1e-6, 1.0 - 1e-6))
        targets = (t > 0).astype(logits.dtype)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        return -jnp.sum(targets * log_probs)
    raise ValueError(f"Unknown loss_type {loss_type!r}")


def grad_reference(
    params: tuple[jax.Array, jax.Array],
    v: jax.Array,
    t: jax.Array,
    *,
    T: float,
    n: int,
    m_exponent: int = 2,
    kind: str = "rect",
) -> tuple[jax.Array, jax.Array]:
    """Analytic gradient of Eq. 14 (Appendix A, feedforward form) for testing ``jax.grad``."""
    W_vis, W_cls = params
    pre = v @ W_vis.T  # (B, K)
    f_n1 = _eval_F(pre / T, kind, n - 1)
    f_n2 = _eval_F(pre / T, kind, n - 2) if n >= 2 else jnp.zeros_like(pre)
    scale_h = 2.0 * float(n) / T
    c = jnp.tanh((scale_h * f_n1) @ W_cls)
    dL_ds = (2.0 * m_exponent) * ((c - t) ** (2 * m_exponent - 1)) * (1.0 - c * c)  # (B, Nc)
    g_cls = (scale_h * f_n1).T @ dL_ds  # (K, Nc)
    dL_dh = (dL_ds @ W_cls.T) * (scale_h * float(n - 1) / T) * f_n2  # (B, K)
    g_vis = dL_dh.T @ v  # (K, Nv)
    return g_vis, g_cls


def schedule(epoch: int, cfg: dict[str, Any]) -> tuple[float, float]:
    """Return ``(lr, T)`` for ``epoch`` (Eq. 12 and Appendix A temperature ramp)."""
    tcfg = cfg.get("train", {})
    wcfg = tcfg.get("window", {})
    lr0 = float(tcfg.get("lr0", wcfg.get("lr0", [0.02])[0]))
    decay = float(wcfg.get("lr_decay", 0.998))
    lr = lr0 * (decay ** epoch)

    n = int(cfg.get("model", {}).get("n", 3))
    if n >= 10:
        T_const = float(tcfg.get("T_const", wcfg.get("T_const", [600.0])[0]))
        return lr, T_const
    T_i = float(tcfg.get("T_i", wcfg.get("T_i", [300.0])[0]))
    T_f = float(tcfg.get("T_f", wcfg.get("T_f", [60.0])[0]))
    ramp = max(1, int(wcfg.get("ramp_epochs", 200)))
    frac = min(1.0, float(epoch) / float(ramp))
    T = T_i + frac * (T_f - T_i)
    return lr, T


def init_state(
    params: tuple[jax.Array, jax.Array],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], jax.Array]:
    """Initialize ``(params, momentum_buffer, epoch)``."""
    vel = (jnp.zeros_like(params[0]), jnp.zeros_like(params[1]))
    return params, vel, jnp.int32(0)


@partial(jax.jit, static_argnames=("n", "m_exponent", "kind", "form", "loss_type", "eps"))
def train_step(
    state: tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], jax.Array],
    batch: tuple[jax.Array, jax.Array],
    *,
    lr: jax.Array | float,
    T: jax.Array | float,
    momentum: jax.Array | float,
    n: int,
    m_exponent: int = 2,
    kind: str = "rect",
    form: str = "feedforward",
    loss_type: str = "power",
    eps: float = 1.0,
) -> tuple[tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array], jax.Array], jax.Array]:
    """Normalized-momentum update (Eq. 13) with ``[-1, 1]`` clipping."""
    params, vel, step = state
    v_b, t_b = batch
    val, grads = jax.value_and_grad(loss)(
        params,
        v_b,
        t_b,
        T=T,
        n=n,
        m_exponent=m_exponent,
        kind=kind,
        form=form,
        loss_type=loss_type,
        eps=eps,
    )
    v_vis = momentum * vel[0] - grads[0]
    v_cls = momentum * vel[1] - grads[1]
    max_per_mem = jnp.maximum(
        jnp.maximum(jnp.max(jnp.abs(v_vis), axis=1, keepdims=True), jnp.max(jnp.abs(v_cls), axis=1, keepdims=True)),
        1e-12,
    )
    W_vis = jnp.clip(params[0] + lr * (v_vis / max_per_mem), -1.0, 1.0)
    W_cls = jnp.clip(params[1] + lr * (v_cls / max_per_mem), -1.0, 1.0)
    return ((W_vis, W_cls), (v_vis, v_cls), step + jnp.int32(1)), val


def evaluate(
    params: tuple[jax.Array, jax.Array],
    x: jax.Array,
    y: jax.Array,
    cfg: dict[str, Any],
    T: float,
) -> dict[str, Any]:
    """Compute test error (%), per-class error, and mean margin."""
    mcfg = cfg.get("model", {})
    n = int(mcfg.get("n", 3))
    kind = str(mcfg.get("energy", "rect"))
    form = str(mcfg.get("classifier", {}).get("form", "feedforward"))
    c = forward(params, x, T=T, n=n, kind=kind, form=form)
    preds = jnp.argmax(c, axis=-1)
    y_arr = jnp.asarray(y, dtype=jnp.int32)
    err = float(jnp.mean(preds != y_arr) * 100.0)
    sorted_c = jnp.sort(c, axis=-1)
    margin = float(jnp.mean(sorted_c[:, -1] - sorted_c[:, -2]))
    return {"test_error": err, "mean_margin": margin}


def train(
    key: jax.Array,
    cfg: dict[str, Any],
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    """Train DenseAM classifier with class-balanced minibatches (D10)."""
    x_tr, y_tr, x_te, y_te = data
    x_tr_pm1 = jnp.asarray(2.0 * x_tr - 1.0, dtype=jnp.float32)
    x_te_pm1 = jnp.asarray(2.0 * x_te - 1.0, dtype=jnp.float32)
    t_tr = to_pm1_labels(y_tr, n_classes=10).astype(jnp.float32)

    mcfg = cfg.get("model", {})
    tcfg = cfg.get("train", {})
    n = int(mcfg.get("n", 3))
    kind = str(mcfg.get("energy", "rect"))
    form = str(mcfg.get("classifier", {}).get("form", "feedforward"))
    K = int(tcfg.get("K", 2000))
    epochs = int(tcfg.get("epochs", 100))
    per_class = int(tcfg.get("batch_per_class", 100))
    m_exp = int(tcfg.get("m_exponent", 2))
    loss_type = str(tcfg.get("loss", "power"))
    eval_every = max(1, int(tcfg.get("eval_every", 10)))
    momentum = float(tcfg.get("momentum", tcfg.get("window", {}).get("momentum", [0.8])[0]))
    init_cfg = tcfg.get("init", {})

    k_init, k_loop = jax.random.split(key)
    params = init_memories(
        k_init,
        K=K,
        Nv=x_tr_pm1.shape[1],
        Nc=10,
        mean=float(init_cfg.get("mean", -0.3)),
        std=float(init_cfg.get("std", 0.3)),
        dtype=jnp.float32,
    )
    state = init_state(params)
    n_batches = max(1, len(x_tr) // (10 * per_class))
    history: dict[str, list[float]] = {"epoch": [], "train_loss": [], "test_error": [], "T": [], "lr": []}

    for ep in range(epochs):
        k_loop, k_ep = jax.random.split(k_loop)
        lr, T_val = schedule(ep, cfg)
        batch_idx = class_balanced_batches(k_ep, y_tr, per_class=per_class, n_batches=n_batches)
        ep_loss = 0.0
        for b_idx in batch_idx:
            state, l_val = train_step(
                state,
                (x_tr_pm1[b_idx], t_tr[b_idx]),
                lr=lr,
                T=T_val,
                momentum=momentum,
                n=n,
                m_exponent=m_exp,
                kind=kind,
                form=form,
                loss_type=loss_type,
            )
            ep_loss += float(l_val)
        if ep % eval_every == 0 or ep == epochs - 1:
            ev = evaluate(state[0], x_te_pm1, y_te, cfg, T=T_val)
            history["epoch"].append(float(ep))
            history["train_loss"].append(ep_loss / n_batches)
            history["test_error"].append(ev["test_error"])
            history["T"].append(T_val)
            history["lr"].append(lr)

    return {"history": history, "params": state[0]}


def epochs_to_threshold(history: dict[str, list[float]], thresh: float = 2.0) -> int | None:
    """Return the first epoch where ``test_error < thresh``, or ``None``."""
    for ep, err in zip(history["epoch"], history["test_error"]):
        if err < thresh:
            return int(ep)
    return None


def sample_window(key: jax.Array, cfg: dict[str, Any]) -> dict[str, float]:
    """Sample one hyperparameter tuple from the paper's Appendix A windows."""
    w = cfg.get("train", {}).get("window", {})
    keys = jax.random.split(key, 5)
    u = lambda k, lo, hi: float(jax.random.uniform(k, minval=lo, maxval=hi))
    return {
        "lr0": u(keys[0], *w.get("lr0", [0.01, 0.04])),
        "momentum": u(keys[1], *w.get("momentum", [0.6, 0.95])),
        "T_const": u(keys[2], *w.get("T_const", [500.0, 700.0])),
        "T_i": u(keys[3], *w.get("T_i", [250.0, 400.0])),
        "T_f": u(keys[4], *w.get("T_f", [30.0, 100.0])),
    }


def hyper_search(
    key: jax.Array,
    cfg: dict[str, Any],
    n_trials: int,
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cache_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Run ``n_trials`` hyperparameter draws with optional hash-based caching."""
    rows = []
    keys = jax.random.split(key, int(n_trials))
    for i, k in enumerate(keys):
        k_hp, k_tr = jax.random.split(k)
        hp = sample_window(k_hp, cfg)
        trial_cfg = {**cfg, "train": {**cfg.get("train", {}), **hp}}
        h = config_hash(trial_cfg)
        cache_path = (cache_root / f"trial_{h}") if cache_root is not None else None
        if cache_path is not None and cache_path.with_suffix(".json").exists():
            res = load_result(cache_path)
            rows.append(res["row"])
            continue
        out = train(k_tr, trial_cfg, data)
        row = {
            "trial": i,
            **hp,
            "final_test_error": out["history"]["test_error"][-1],
            "epochs_to_2pct": epochs_to_threshold(out["history"], 2.0),
        }
        if cache_path is not None:
            save_result(cache_path, {"row": row})
        rows.append(row)
    return rows


def memories_as_images(W_vis: jax.Array, shape: tuple[int, int] = (28, 28)) -> np.ndarray:
    """Reshape ``(K, 784)`` visible memory weights to ``(K, 28, 28)`` images."""
    arr = np.asarray(W_vis)
    return arr.reshape((arr.shape[0], *shape))