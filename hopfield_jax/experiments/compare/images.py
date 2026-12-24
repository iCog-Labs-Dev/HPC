"""Image recall, square occlusion, held-out queries, label completion, and classification."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.data import (
    binarize,
    dataset_meta,
    load_dataset,
    stratified_sample,
    synthetic_digits,
    to_pm1_labels,
)
from hopfield_jax.core.metrics import (
    best_match,
    bit_error_fraction,
    exact_all_units,
    participation_ratio,
    recalled,
    separation_stats,
)
from hopfield_jax.core.patterns import flip_fraction, occlude_square
from hopfield_jax.core.stats import mcnemar_exact, summarize
from hopfield_jax.core.utils import Timer, make_key, save_result
from hopfield_jax.experiments.run import ClaimRecord, ExperimentResult
from hopfield_jax.models import build_from_variant, select_variants
from hopfield_jax.models.hopfield_2016 import DenseAM
from hopfield_jax.models.hopfield_2016_train import train as train_dam


def _get_image_data(
    cfg: dict[str, Any], mode: str, dataset_name: str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, dict[str, Any]]:
    icfg = cfg["protocol"]["images"]
    ds_name = str(dataset_name or icfg.get("dataset", "mnist"))
    try:
        x_tr, y_tr, x_te, y_te = load_dataset(ds_name, allow_download=False)
        meta = dataset_meta(ds_name)
        return x_tr, y_tr, x_te, y_te, False, meta
    except FileNotFoundError:
        if mode == "full":
            raise
        if icfg.get("allow_synthetic", False) or mode == "quick":
            x_all, y_all = synthetic_digits(make_key(0, 99), n_per_class=60)
            x_all = np.asarray(x_all).reshape(10, 60, -1)
            y_all = np.asarray(y_all).reshape(10, 60)
            x_tr = x_all[:, :40, :].reshape(-1, x_all.shape[-1])
            y_tr = y_all[:, :40].reshape(-1)
            x_te = x_all[:, 40:, :].reshape(-1, x_all.shape[-1])
            y_te = y_all[:, 40:].reshape(-1)
            return x_tr, y_tr, x_te, y_te, True, {"name": ds_name, "sha256": None}
        raise


def _target_datasets(cfg: dict[str, Any], mode: str) -> list[str]:
    icfg = cfg["protocol"]["images"]
    ds_list = list(icfg.get("datasets", [icfg.get("dataset", "mnist")]))
    return ds_list[:1] if mode == "quick" else ds_list


def _var_for_mode(var: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode != "quick" or not var["id"].startswith("h84_"):
        return var
    v = copy.deepcopy(var)
    v.setdefault("override", {}).setdefault("run", {}).update({"t_max": 30.0, "tol": 1e-4})
    return v


def _try_build(var: dict[str, Any], cfg: dict[str, Any], pats: jax.Array, mode: str):
    try:
        return build_from_variant(_var_for_mode(var, mode), cfg, pats)
    except ModuleNotFoundError:
        return None


def image_recall(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        icfg = cfg["protocol"]["images"]
        seeds = cfg["protocol"]["seeds"][:2] if mode == "quick" else cfg["protocol"]["seeds"]
        max_q = 30 if mode == "quick" else int(icfg["queries"])
        noises = icfg["noise"][:2] if mode == "quick" else icfg["noise"]
        thresh = float(cfg["protocol"]["success"]["threshold"])
        rows = []
        meta_map: dict[str, Any] = {}
        # Paired exact-recall flags for Claim B3 (dam17_async vs dam_n3 at largest K, noise=0.1)
        b3_flags: dict[str, dict[str, list[np.ndarray]]] = {}

        for ds_name in _target_datasets(cfg, mode):
            x_tr, y_tr, _, _, is_syn, meta = _get_image_data(cfg, mode, ds_name)
            meta_map[ds_name] = meta
            K_list = [10, 50] if mode == "quick" else [k for k in icfg["K"] if k <= len(x_tr)]
            k_target = K_list[-1]
            for K in K_list:
                n_q = min(max_q, K)
                for var in select_variants(cfg):
                    vid = var["id"]
                    for noise in noises:
                        per_seed_rec, per_seed_exact, per_seed_ber = [], [], []
                        skipped = False
                        for s in seeds:
                            idx = stratified_sample(s, y_tr, K)
                            pats = binarize(x_tr[idx], thresh=float(icfg["binarize"])).astype(jnp.float32)
                            model = _try_build(var, cfg, pats, mode)
                            if model is None:
                                skipped = True
                                break
                            cues = flip_fraction(make_key(s, K, int(noise * 100)), pats[:n_q], float(noise))
                            res = model.recall(cues, make_key(s, K, 1))
                            rec_mask = recalled(res.state, pats, jnp.arange(n_q), thresh=thresh)
                            ex_mask = exact_all_units(res.state, pats[:n_q])
                            ber_vals = bit_error_fraction(res.state, pats[:n_q], allow_complement=True)
                            per_seed_rec.append(float(jnp.mean(rec_mask)))
                            per_seed_exact.append(float(jnp.mean(ex_mask)))
                            per_seed_ber.append(float(jnp.mean(ber_vals)))
                            if K == k_target and abs(float(noise) - 0.1) < 1e-9 and vid in {"dam17_async", "dam_n3"}:
                                b3_flags.setdefault(ds_name, {}).setdefault(vid, []).append(np.asarray(ex_mask, dtype=bool))
                        if skipped:
                            continue
                        sm = summarize(per_seed_rec)
                        rows.append({
                            "dataset": ds_name,
                            "dataset_sha256": meta.get("sha256"),
                            "variant": vid,
                            "K": K,
                            "n_queries": n_q,
                            "noise": float(noise),
                            "retrieval": sm["mean"],
                            "sem": sm["sem"],
                            "exact": summarize(per_seed_exact)["mean"],
                            "ber": summarize(per_seed_ber)["mean"],
                            "per_seed": per_seed_rec,
                            "synthetic": is_syn,
                        })

        # Evaluate Claim B3 if both variants ran
        b3_notes = []
        b3_pass = True
        b3_tested = False
        for ds_name, vmap in b3_flags.items():
            if "dam17_async" in vmap and "dam_n3" in vmap:
                b3_tested = True
                a = np.concatenate(vmap["dam17_async"])
                b = np.concatenate(vmap["dam_n3"])
                b10 = int(np.sum(a & ~b))
                b01 = int(np.sum(~a & b))
                pval = mcnemar_exact(b01, b10)
                b3_pass = b3_pass and (float(np.mean(a)) >= float(np.mean(b)))
                b3_notes.append(f"{ds_name}: dam17={np.mean(a):.3f} vs dam_n3={np.mean(b):.3f} (p={pval:.3g})")
        claims = [
            ClaimRecord(
                claim_id="CMP_B3",
                source="2017 vs 2016 B3",
                statement="dam17_async >= dam_n3 on correlated image recall at large K, 10% flips",
                expected="dam17_async >= dam_n3 (McNemar p < 0.05 for strictly greater)",
                measured="; ".join(b3_notes) if b3_notes else "not_tested",
                tolerance="McNemar p < 0.05",
                verdict="not_tested" if (mode == "quick" or not b3_tested) else ("reproduced" if b3_pass else "deviated"),
                note="quick mode or variants not in active group" if (mode == "quick" or not b3_tested) else "",
            )
        ]
        save_result(out_dir / "data" / "image_recall", {"rows": rows, "datasets": meta_map})
    return ExperimentResult(id="image_recall", tables={"image_recall": rows}, claims=claims, runtime_s=timer.elapsed)


def image_occlusion(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    """Benchmark B-OCC: random square occlusion completion on binarized images."""
    timer = Timer()
    with timer:
        icfg = cfg["protocol"]["images"]
        seeds = cfg["protocol"]["seeds"][:2] if mode == "quick" else cfg["protocol"]["seeds"]
        sides = list(icfg.get("occlusion_side", [7, 10, 14]))
        if mode == "quick":
            sides = sides[:2]
        K = 50 if mode == "quick" else min(1000, max(icfg["K"]))
        n_q = min(30 if mode == "quick" else int(icfg["queries"]), K)
        rows = []
        for ds_name in _target_datasets(cfg, mode):
            x_tr, y_tr, _, _, is_syn, meta = _get_image_data(cfg, mode, ds_name)
            side_hw = int(round(x_tr.shape[1] ** 0.5))
            for side in sides:
                for var in select_variants(cfg):
                    ex_s, ber_s = [], []
                    skipped = False
                    for s in seeds:
                        idx = stratified_sample(s, y_tr, K)
                        pats = binarize(x_tr[idx], thresh=float(icfg["binarize"])).astype(jnp.float32)
                        model = _try_build(var, cfg, pats, mode)
                        if model is None:
                            skipped = True
                            break
                        cues, known = occlude_square(
                            make_key(s, K, int(side), 210), pats[:n_q], int(side), shape=(side_hw, side_hw), fill=-1.0
                        )
                        res = model.recall(cues, make_key(s, K, int(side), 211))
                        ex_s.append(float(jnp.mean(exact_all_units(res.state, pats[:n_q]))))
                        ber_s.append(float(jnp.mean(bit_error_fraction(res.state, pats[:n_q], allow_complement=True))))
                    if skipped:
                        continue
                    rows.append({
                        "dataset": ds_name,
                        "dataset_sha256": meta.get("sha256"),
                        "variant": var["id"],
                        "K": K,
                        "occlusion_side": int(side),
                        "exact": summarize(ex_s)["mean"],
                        "pixel_error": summarize(ber_s)["mean"],
                        "synthetic": is_syn,
                    })
        save_result(out_dir / "data" / "image_occlusion", {"rows": rows})
    return ExperimentResult(id="image_occlusion", tables={"image_occlusion": rows}, runtime_s=timer.elapsed)


def held_out_queries(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    """Benchmark B-LOAD: held-out test queries against stored training memories + separation stats."""
    timer = Timer()
    with timer:
        icfg = cfg["protocol"]["images"]
        K = 50 if mode == "quick" else 1000
        n_q = 40 if mode == "quick" else min(500, int(icfg["queries"]))
        rows = []
        geom_rows = []
        for ds_name in _target_datasets(cfg, mode):
            x_tr, y_tr, x_te, y_te, is_syn, meta = _get_image_data(cfg, mode, ds_name)
            idx = stratified_sample(0, y_tr, K)
            pats = binarize(x_tr[idx], thresh=float(icfg["binarize"])).astype(jnp.float32)
            y_mem = y_tr[idx]
            cues = binarize(x_te[:n_q], thresh=float(icfg["binarize"])).astype(jnp.float32)
            y_q = y_te[:n_q]
            sep = separation_stats(pats[: min(K, 500)])
            geom_rows.append({"dataset": ds_name, "K": K, "sep_min": sep["min"], "sep_median": sep["median"], "sep_mean": sep["mean"], "synthetic": is_syn})
            for var in select_variants(cfg):
                model = _try_build(var, cfg, pats, mode)
                if model is None:
                    continue
                res = model.recall(cues, make_key(0, K, 220))
                rec_idx, _, abs_ov = best_match(res.state, pats)
                cls_acc = float(np.mean(y_mem[np.asarray(rec_idx)] == y_q))
                rows.append({
                    "dataset": ds_name,
                    "dataset_sha256": meta.get("sha256"),
                    "variant": var["id"],
                    "K": K,
                    "held_out_class_acc": cls_acc,
                    "mean_abs_overlap": float(jnp.mean(abs_ov)),
                    "synthetic": is_syn,
                })
        save_result(out_dir / "data" / "held_out_queries", {"rows": rows, "geometry": geom_rows})
    return ExperimentResult(
        id="held_out_queries",
        tables={"held_out_queries": rows, "dataset_geometry": geom_rows},
        runtime_s=timer.elapsed,
    )


def label_completion(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, y_tr, _, _, is_syn, meta = _get_image_data(cfg, mode)
        seeds = cfg["protocol"]["seeds"][:2] if mode == "quick" else cfg["protocol"]["seeds"]
        K = 40 if mode == "quick" else 200
        rows = []
        for var in select_variants(cfg):
            per_seed = []
            skipped = False
            for s in seeds:
                idx = stratified_sample(s, y_tr, K)
                imgs = binarize(x_tr[idx], thresh=0.5).astype(jnp.float32)
                lbls = to_pm1_labels(y_tr[idx], n_classes=10).astype(jnp.float32)
                pats = jnp.concatenate([imgs, lbls], axis=1)
                clamp = jnp.concatenate([jnp.ones((imgs.shape[1],), dtype=jnp.bool_), jnp.zeros((10,), dtype=jnp.bool_)])
                cues = jnp.concatenate([imgs, -jnp.ones_like(lbls)], axis=1)
                model = _try_build(var, cfg, pats, mode)
                if model is None:
                    skipped = True
                    break
                res = model.recall(cues, make_key(s, K, 3), clamp=clamp)
                per_seed.append(float(jnp.mean(jnp.all(res.state[:, imgs.shape[1] :] == lbls, axis=1))))
            if skipped:
                continue
            sm = summarize(per_seed)
            rows.append({
                "variant": var["id"],
                "K": K,
                "label_accuracy": sm["mean"],
                "sem": sm["sem"],
                "per_seed": per_seed,
                "dataset_sha256": meta.get("sha256"),
                "synthetic": is_syn,
            })
        save_result(out_dir / "data" / "label_completion", {"rows": rows})
    return ExperimentResult(id="label_completion", tables={"label_completion": rows}, runtime_s=timer.elapsed)


def nn_limit(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, y_tr, _, _, is_syn, meta = _get_image_data(cfg, mode)
        K = 50 if mode == "quick" else 200
        n_q = min(30 if mode == "quick" else int(cfg["protocol"]["images"]["queries"]), K)
        idx = stratified_sample(0, y_tr, K)
        pats = binarize(x_tr[idx], thresh=0.5).astype(jnp.float32)
        cues = flip_fraction(make_key(0, K, 5), pats[:n_q], 0.2)
        nn_idx, _, _ = best_match(cues, pats)
        rows = []
        for var in select_variants(cfg):
            model = _try_build(var, cfg, pats, mode)
            if model is None:
                continue
            res = model.recall(cues, make_key(0, K, 6))
            rec_idx, _, _ = best_match(res.state, pats)
            rows.append({
                "variant": var["id"],
                "K": K,
                "nn_agreement": float(jnp.mean(rec_idx == nn_idx)),
                "dataset_sha256": meta.get("sha256"),
                "synthetic": is_syn,
            })
        save_result(out_dir / "data" / "nn_limit", {"rows": rows})
    return ExperimentResult(id="nn_limit", tables={"nn_limit": rows}, runtime_s=timer.elapsed)


def classification(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, y_tr, x_te, y_te, is_syn, meta = _get_image_data(cfg, mode)
        icfg = cfg["protocol"]["images"]
        rows = []
        sq_te = np.sum(x_te * x_te, axis=1, keepdims=True)
        sq_tr = np.sum(x_tr * x_tr, axis=1, keepdims=True).T
        dists = sq_te + sq_tr - 2.0 * (x_te @ x_tr.T)
        nn_preds = y_tr[np.argmin(dists, axis=1)]
        rows.append({"model": "1NN", "test_error": float(np.mean(nn_preds != y_te) * 100.0), "dataset_sha256": meta.get("sha256"), "synthetic": is_syn})
        for n in icfg["classifier_n"]:
            tcfg = {
                "model": {"name": "hopfield_2016", "energy": "rect", "n": n, "classifier": {"form": "feedforward"}},
                "train": {"K": 100 if mode == "quick" else 2000, "epochs": 10 if mode == "quick" else 200, "batch_per_class": 10 if mode == "quick" else 100, "m_exponent": 2, "eval_every": 5},
            }
            out = train_dam(make_key(0, n), tcfg, (x_tr, y_tr, x_te, y_te))
            rows.append({"model": f"dam_n{n}", "test_error": out["history"]["test_error"][-1], "dataset_sha256": meta.get("sha256"), "synthetic": is_syn})
        save_result(out_dir / "data" / "classification", {"rows": rows})
    return ExperimentResult(id="classification", tables={"classification": rows}, runtime_s=timer.elapsed)


def learned_vs_raw(cfg: dict[str, Any], mode: str, out_dir: Path, **kw: Any) -> ExperimentResult:
    timer = Timer()
    with timer:
        x_tr, y_tr, x_te, y_te, is_syn, meta = _get_image_data(cfg, mode)
        K = 50
        tcfg = {
            "model": {"name": "hopfield_2016", "energy": "rect", "n": 3, "classifier": {"form": "feedforward"}},
            "train": {"K": K, "epochs": 8, "batch_per_class": 10, "m_exponent": 2, "eval_every": 4},
        }
        out = train_dam(make_key(0, 77), tcfg, (x_tr, y_tr, x_te, y_te))
        learned_xi = jnp.where(out["params"][0] >= 0, 1.0, -1.0).astype(jnp.float32)
        idx = stratified_sample(0, y_tr, K)
        raw_xi = binarize(x_tr[idx], thresh=0.5).astype(jnp.float32)
        cues = binarize(x_te[:20], thresh=0.5).astype(jnp.float32)
        rows = []
        for name, xi in [("raw", raw_xi), ("learned", learned_xi)]:
            m = DenseAM(xi=xi, n=3, energy_kind="rect", scale=float(xi.shape[1]))
            ov = m.overlaps(cues) / xi.shape[1]
            rows.append({"memory_type": name, "participation_ratio": participation_ratio(ov), "dataset_sha256": meta.get("sha256"), "synthetic": is_syn})
        save_result(out_dir / "data" / "learned_vs_raw", {"rows": rows})
    return ExperimentResult(id="learned_vs_raw", tables={"learned_vs_raw": rows}, runtime_s=timer.elapsed)


EXPERIMENTS = {
    "image_recall": image_recall,
    "image_occlusion": image_occlusion,
    "held_out_queries": held_out_queries,
    "label_completion": label_completion,
    "nn_limit": nn_limit,
    "classification": classification,
    "learned_vs_raw": learned_vs_raw,
}
