"""Image recall, label completion, nearest-neighbor limit, and MNIST classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.data import binarize, load_mnist, synthetic_digits, to_pm1_labels
from hopfield_jax.core.metrics import best_match, participation_ratio, recalled
from hopfield_jax.core.patterns import flip_fraction, occlude
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult
from hopfield_jax.models import build_from_variant
from hopfield_jax.models.hopfield_2016 import DenseAM
from hopfield_jax.models.hopfield_2016_train import train as train_dam


def _get_image_data(cfg: dict[str, Any], mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    icfg = cfg["protocol"]["images"]
    try:
        x_tr, y_tr, x_te, y_te = load_mnist(allow_download=False)
        return x_tr, y_tr, x_te, y_te, False
    except FileNotFoundError:
        if icfg.get("allow_synthetic", False) or mode == "quick":
            x_tr, y_tr = synthetic_digits(make_key(0, 99), n_per_class=40)
            x_te, y_te = synthetic_digits(make_key(1, 99), n_per_class=20)
            return np.asarray(x_tr), np.asarray(y_tr), np.asarray(x_te), np.asarray(y_te), True
        raise


def image_recall(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, y_tr, _, _, is_syn = _get_image_data(cfg, mode)
        icfg = cfg["protocol"]["images"]
        K_list = [10, 50] if mode == "quick" else [k for k in icfg["K"] if k <= len(x_tr)]
        n_q = min(30 if mode == "quick" else int(icfg["queries"]), K_list[0])
        thresh = float(cfg["protocol"]["success"]["threshold"])
        rows = []
        for K in K_list:
            pats = binarize(x_tr[:K], thresh=float(icfg["binarize"])).astype(jnp.float64)
            for var in cfg["models"]:
                model = build_from_variant(var, cfg, pats)
                for noise in icfg["noise"][:2] if mode == "quick" else icfg["noise"]:
                    cues = flip_fraction(make_key(0, K, int(noise * 100)), pats[:n_q], float(noise))
                    res = model.recall(cues, make_key(0, K, 1))
                    rec = float(jnp.mean(recalled(res.state, pats, jnp.arange(n_q), thresh=thresh)))
                    rows.append({"variant": var["id"], "K": K, "noise": noise, "retrieval": rec, "synthetic": is_syn})
        save_result(out_dir / "data" / "image_recall", {"rows": rows})
    return ExperimentResult(id="image_recall", tables={"image_recall": rows}, runtime_s=timer.elapsed)


def label_completion(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, y_tr, _, _, is_syn = _get_image_data(cfg, mode)
        K = 40 if mode == "quick" else 200
        imgs = binarize(x_tr[:K], thresh=0.5).astype(jnp.float64)
        lbls = to_pm1_labels(y_tr[:K], n_classes=10).astype(jnp.float64)
        pats = jnp.concatenate([imgs, lbls], axis=1)
        clamp = jnp.concatenate([jnp.ones((imgs.shape[1],), dtype=jnp.bool_), jnp.zeros((10,), dtype=jnp.bool_)])
        cues = jnp.concatenate([imgs, -jnp.ones_like(lbls)], axis=1)
        rows = []
        for var in cfg["models"]:
            model = build_from_variant(var, cfg, pats)
            res = model.recall(cues, make_key(0, K, 3), clamp=clamp)
            acc = float(jnp.mean(jnp.all(res.state[:, imgs.shape[1] :] == lbls, axis=1)))
            rows.append({"variant": var["id"], "K": K, "label_accuracy": acc, "synthetic": is_syn})
        save_result(out_dir / "data" / "label_completion", {"rows": rows})
    return ExperimentResult(id="label_completion", tables={"label_completion": rows}, runtime_s=timer.elapsed)


def nn_limit(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, _, _, _, is_syn = _get_image_data(cfg, mode)
        K = 50 if mode == "quick" else 200
        pats = binarize(x_tr[:K], thresh=0.5).astype(jnp.float64)
        cues = flip_fraction(make_key(0, K, 5), pats[:30], 0.2)
        nn_idx, _, _ = best_match(cues, pats)
        rows = []
        for n in [2, 3, 5, 10]:
            model = DenseAM(xi=pats, n=n, energy_kind="rect", scale=float(pats.shape[1]))
            res = model.recall(cues, make_key(0, n, 6))
            rec_idx, _, _ = best_match(res.state, pats)
            rows.append({"n": n, "nn_agreement": float(jnp.mean(rec_idx == nn_idx)), "synthetic": is_syn})
        save_result(out_dir / "data" / "nn_limit", {"rows": rows})
    return ExperimentResult(id="nn_limit", tables={"nn_limit": rows}, runtime_s=timer.elapsed)


def classification(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, y_tr, x_te, y_te, is_syn = _get_image_data(cfg, mode)
        icfg = cfg["protocol"]["images"]
        rows = []
        # 1-NN reference
        dots = x_te @ x_tr.T
        nn_preds = y_tr[np.argmax(dots, axis=1)]
        rows.append({"model": "1NN", "test_error": float(np.mean(nn_preds != y_te) * 100.0), "synthetic": is_syn})
        for n in icfg["classifier_n"]:
            tcfg = {
                "model": {"name": "hopfield_2016", "energy": "rect", "n": n, "classifier": {"form": "feedforward"}},
                "train": {"K": 100 if mode == "quick" else 2000, "epochs": 10 if mode == "quick" else 200, "batch_per_class": 10 if mode == "quick" else 100, "m_exponent": 2, "eval_every": 5},
            }
            out = train_dam(make_key(0, n), tcfg, (x_tr, y_tr, x_te, y_te))
            rows.append({"model": f"dam_n{n}", "test_error": out["history"]["test_error"][-1], "synthetic": is_syn})
        save_result(out_dir / "data" / "classification", {"rows": rows})
    return ExperimentResult(id="classification", tables={"classification": rows}, runtime_s=timer.elapsed)


def learned_vs_raw(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, y_tr, x_te, y_te, is_syn = _get_image_data(cfg, mode)
        K = 50
        tcfg = {
            "model": {"name": "hopfield_2016", "energy": "rect", "n": 3, "classifier": {"form": "feedforward"}},
            "train": {"K": K, "epochs": 8, "batch_per_class": 10, "m_exponent": 2, "eval_every": 4},
        }
        out = train_dam(make_key(0, 77), tcfg, (x_tr, y_tr, x_te, y_te))
        learned_xi = jnp.where(out["params"][0] >= 0, 1.0, -1.0).astype(jnp.float64)
        raw_xi = binarize(x_tr[:K], thresh=0.5).astype(jnp.float64)
        cues = binarize(x_te[:20], thresh=0.5).astype(jnp.float64)
        rows = []
        for name, xi in [("raw", raw_xi), ("learned", learned_xi)]:
            m = DenseAM(xi=xi, n=3, energy_kind="rect", scale=float(xi.shape[1]))
            ov = m.overlaps(cues) / xi.shape[1]
            rows.append({"memory_type": name, "participation_ratio": participation_ratio(ov), "synthetic": is_syn})
        save_result(out_dir / "data" / "learned_vs_raw", {"rows": rows})
    return ExperimentResult(id="learned_vs_raw", tables={"learned_vs_raw": rows}, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "image_recall": image_recall,
    "label_completion": label_completion,
    "nn_limit": nn_limit,
    "classification": classification,
    "learned_vs_raw": learned_vs_raw,
}