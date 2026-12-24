"""Benchmark B-ROBUST: noise/flip-budget robustness and out-of-distribution rubbish inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.data import binarize, stratified_sample, to_pm1_labels
from hopfield_jax.core.patterns import flip_fraction, random_states
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.compare.images import _get_image_data
from hopfield_jax.experiments.run import ExperimentResult
from hopfield_jax.models.hopfield_2017 import ExpDenseAM


def flip_and_rubbish_robustness(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    """Measure class error vs flip budget (0-40%) and confident-class rate on uniform noise images."""
    timer = Timer()
    with timer:
        x_tr, y_tr, x_te, y_te, is_syn, meta = _get_image_data(cfg, mode)
        K = 80 if mode == "quick" else 1000
        n_q = min(40 if mode == "quick" else 300, len(x_te))
        idx = stratified_sample(0, y_tr, min(K, len(x_tr)))
        imgs_tr = binarize(x_tr[idx], thresh=0.5).astype(jnp.float32)
        lbls_tr = to_pm1_labels(y_tr[idx], n_classes=10).astype(jnp.float32)
        pats = jnp.concatenate([imgs_tr, lbls_tr], axis=1)
        N_img = imgs_tr.shape[1]
        clamp = jnp.concatenate([jnp.ones((N_img,), dtype=jnp.bool_), jnp.zeros((10,), dtype=jnp.bool_)])
        m17 = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "parallel1"}})

        imgs_te = binarize(x_te[:n_q], thresh=0.5).astype(jnp.float32)
        y_q = y_te[:n_q]
        budgets = [0.0, 0.1, 0.2, 0.4] if mode == "quick" else [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]
        rows = []
        for frac in budgets:
            noisy = flip_fraction(make_key(0, int(frac * 100), 801), imgs_te, float(frac))
            cues = jnp.concatenate([noisy, -jnp.ones((n_q, 10), dtype=jnp.float32)], axis=1)
            res = m17.recall(cues, make_key(0, 802), clamp=clamp)
            scores = np.asarray(res.aux["mixture"][:, N_img:])
            preds = np.argmax(scores, axis=-1)
            rows.append({
                "model": "dam17_par1",
                "flip_budget": float(frac),
                "test_error": float(np.mean(preds != y_q) * 100.0),
                "synthetic": is_syn,
            })

        # Out-of-distribution uniform ±1 rubbish images: fraction with confident margin (> 0.5)
        rubbish = random_states(make_key(0, 803), n_q, N_img, dtype=jnp.float32)
        cues_rub = jnp.concatenate([rubbish, -jnp.ones((n_q, 10), dtype=jnp.float32)], axis=1)
        res_rub = m17.recall(cues_rub, make_key(0, 804), clamp=clamp)
        rub_scores = np.sort(np.asarray(res_rub.aux["mixture"][:, N_img:]), axis=-1)
        rub_margins = rub_scores[:, -1] - rub_scores[:, -2]
        rub_row = [{
            "model": "dam17_par1",
            "rubbish_confident_frac": float(np.mean(rub_margins > 0.5)),
            "rubbish_mean_margin": float(np.mean(rub_margins)),
            "synthetic": is_syn,
        }]
        save_result(out_dir / "data" / "flip_and_rubbish_robustness", {"rows": rows, "rubbish": rub_row, "dataset_meta": meta})
    return ExperimentResult(
        id="flip_and_rubbish_robustness",
        tables={"flip_robustness": rows, "rubbish_ood": rub_row},
        runtime_s=timer.elapsed,
    )


EXPERIMENTS = {
    "flip_and_rubbish_robustness": flip_and_rubbish_robustness,
}
