"""Krotov & Hopfield (2016) Dense Associative Memory (NeurIPS 2016, arXiv:1606.01164).

Implements Eqs. 2-6 (polynomial and rectified polynomial energies, asynchronous energy-
difference update, capacity bounds), XOR/parity tasks, and Eqs. 9-11 (duality with
one-hidden-layer feedforward networks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from hopfield_jax.core.data import parity_dataset, to_pm1_labels, xor_dataset
from hopfield_jax.core.dynamics import AsyncSpec, batch_recall
from hopfield_jax.core.interface import RecallResult

onehot_to_pm1 = to_pm1_labels


def _eval_F(x: jax.Array, energy_kind: str, n: int) -> jax.Array:
    if energy_kind == "power":
        return x ** n
    if energy_kind == "rect":
        return jnp.where(x >= 0.0, x, 0.0) ** n
    raise ValueError(f"Unknown energy_kind {energy_kind!r}; expected 'power' or 'rect'")


def _eval_dF(x: jax.Array, energy_kind: str, n: int) -> jax.Array:
    if energy_kind == "power":
        return float(n) * (x ** (n - 1))
    if energy_kind == "rect":
        return float(n) * (jnp.where(x >= 0.0, x, 0.0) ** (n - 1))
    raise ValueError(f"Unknown energy_kind {energy_kind!r}; expected 'power' or 'rect'")


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["xi"],
    meta_fields=["n", "energy_kind", "scale", "default_max_sweeps"],
)
@dataclass(frozen=True)
class DenseAM:
    """Dense Associative Memory (2016) registered as a JAX pytree."""

    xi: jax.Array
    n: int = 3
    energy_kind: str = "power"
    scale: float = 1.0
    default_max_sweeps: int = 100

    name: ClassVar[str] = "hopfield_2016"
    family: ClassVar[str] = "poly"
    jittable: ClassVar[bool] = True
    DEFAULT_TEST_CONFIG: ClassVar[dict[str, Any]] = {"model": {"name": "hopfield_2016", "n": 3, "energy": "power"}}

    @property
    def n_units(self) -> int:
        return int(self.xi.shape[1])

    @property
    def n_memories(self) -> int:
        return int(self.xi.shape[0])

    @property
    def n_params(self) -> int:
        return int(self.xi.shape[0] * self.xi.shape[1])

    def cost_per_update(self, K: int) -> float:
        return float(2 * K * self.n + K)

    @classmethod
    def fit(cls, patterns: jax.Array, cfg: dict[str, Any]) -> DenseAM:
        """Store ``(K, N)`` patterns as ``xi`` (no weight matrix formed)."""
        mcfg = cfg.get("model", {})
        rcfg = cfg.get("run", {})
        xi = jnp.array(patterns, copy=True)
        N = xi.shape[1]
        n = int(mcfg.get("n", 3))
        energy_kind = str(mcfg.get("energy", "power"))
        scale_raw = mcfg.get("overlap_scale", "N")
        scale = float(N) if scale_raw == "N" else float(scale_raw)
        max_sweeps = int(rcfg.get("max_sweeps", 100))
        return cls(
            xi=xi,
            n=n,
            energy_kind=energy_kind,
            scale=scale,
            default_max_sweeps=max_sweeps,
        )

    def F(self, x: jax.Array) -> jax.Array:
        """Evaluate scaled energy nonlinearity ``F(x / scale)`` (Section 0.7)."""
        return _eval_F(x / self.scale, self.energy_kind, self.n)

    def dF(self, x: jax.Array) -> jax.Array:
        """Exact derivative ``d/dx F(x / scale)``."""
        return _eval_dF(x / self.scale, self.energy_kind, self.n) / self.scale

    def overlaps(self, s: jax.Array) -> jax.Array:
        """Compute unnormalized overlaps ``xi @ s`` (shape ``(K,)`` or ``(B, K)``)."""
        s_arr = jnp.asarray(s, dtype=self.xi.dtype)
        return s_arr @ self.xi.T

    def energy(self, s: jax.Array) -> jax.Array:
        """Compute Dense AM energy ``-sum_mu F(xi^mu . s)`` (Eq. 2)."""
        return -jnp.sum(self.F(self.overlaps(s)))

    def async_spec(self) -> AsyncSpec:
        """Return ``AsyncSpec`` implementing Eq. 4 energy-difference updates."""
        xi = self.xi
        F_fn = self.F

        def _site_gap(s: jax.Array, m: jax.Array, i: jax.Array) -> jax.Array:
            col = xi[:, i]
            rest = m - col * s[i]
            return jnp.sum(F_fn(rest + col) - F_fn(rest - col))

        return AsyncSpec(
            init_cache=lambda s: xi @ s,
            site_gap=_site_gap,
            update_cache=lambda s, m, i, new_si: m + xi[:, i] * (new_si - s[i]),
        )

    def recall(
        self,
        cues: jax.Array,
        key: jax.Array,
        *,
        clamp: jax.Array | None = None,
        max_steps: int | None = None,
    ) -> RecallResult:
        """Run asynchronous recall from ``(B, N)`` or ``(N,)`` cues."""
        cues2 = jnp.atleast_2d(jnp.asarray(cues, dtype=self.xi.dtype))
        sweeps = self.default_max_sweeps if max_steps is None else int(max_steps)
        chunk = 64 if cues2.shape[0] * self.n_memories > 200_000 else None
        res = batch_recall(
            self.async_spec(), cues2, key, max_sweeps=sweeps, clamp=clamp, chunk=chunk
        )
        energies = jax.vmap(self.energy)(res.state)
        final_ov = self.overlaps(res.state)
        return RecallResult(
            state=res.state,
            energy=energies,
            steps=res.steps,
            converged=res.converged,
            aux={"overlaps": final_ov},
        )

    def is_fixed_point(self, s: jax.Array) -> jax.Array:
        """Return True iff every unit is stable under Eq. 4 with tie-keep (D1)."""
        s_arr = jnp.asarray(s, dtype=self.xi.dtype)
        m = self.xi @ s_arr
        spec = self.async_spec()
        gaps = jax.vmap(lambda i: spec.site_gap(s_arr, m, i))(jnp.arange(self.n_units))
        return jnp.all(s_arr * gaps >= 0.0)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": "pairwise" if self.n == 2 and self.energy_kind == "power" else self.family,
            "N": self.n_units,
            "K": self.n_memories,
            "n": self.n,
            "energy_kind": self.energy_kind,
            "scale": self.scale,
        }


def _double_factorial(k: int) -> int:
    if k <= 1:
        return 1
    res = 1
    for v in range(k, 0, -2):
        res *= v
    return res


def capacity_error_free(N: int, n: int) -> float:
    """Error-free capacity ``N^{n-1} / (2 * (2n-3)!! * ln N)`` (Eq. 6)."""
    df = _double_factorial(2 * int(n) - 3)
    return float((N ** (n - 1)) / (2.0 * df * math.log(N)))


def theory_stats(N: int, K: int, n: int) -> dict[str, float]:
    """Theoretical signal mean, noise variance ``Omega_n (K-1) N^{n-1}``, and capacities (Eqs. 5-6)."""
    df = _double_factorial(2 * int(n) - 3)
    omega_n = 4.0 * (n ** 2) * df
    signal = float((N ** n) - ((N - 2) ** n))
    var = omega_n * max(K - 1, 0) * (N ** (n - 1))
    k_no_err = capacity_error_free(N, n)
    return {
        "signal_mean": signal,
        "noise_var": var,
        "omega_n": omega_n,
        "K_no_errors": k_no_err,
    }


def stability_first_step(
    xi: jax.Array, s: jax.Array, n: int = 3, energy_kind: str = "power"
) -> dict[str, float]:
    """Measure first-step bit-error rate and empirical gap statistics for a stored pattern."""
    model = DenseAM(xi=jnp.asarray(xi), n=n, energy_kind=energy_kind, scale=1.0)
    s_arr = jnp.asarray(s, dtype=model.xi.dtype)
    m = model.xi @ s_arr
    spec = model.async_spec()
    gaps = jax.vmap(lambda i: spec.site_gap(s_arr, m, i))(jnp.arange(model.n_units))
    aligned = gaps * s_arr
    return {
        "bit_error_rate": float(jnp.mean(aligned < 0.0)),
        "gap_mean": float(jnp.mean(aligned)),
        "gap_var": float(jnp.var(aligned)),
    }


def xor_memories(dtype: jnp.dtype = jnp.float64) -> jax.Array:
    """Return the four +/-1 XOR memories (K=4 > N=3)."""
    return xor_dataset(dtype=dtype)


def parity_memories(m: int, dtype: jnp.dtype = jnp.float64) -> jax.Array:
    """Return the ``2^m`` +/-1 m-bit parity memories."""
    return parity_dataset(m, dtype=dtype)


def solve_by_clamping(model: DenseAM, x_bits: jax.Array, key: jax.Array) -> jax.Array:
    """Clamp input bits ``x_bits (B, m)``, initialize output randomly, recall, return output."""
    x2 = jnp.atleast_2d(jnp.asarray(x_bits, dtype=model.xi.dtype))
    B, m = x2.shape
    k_init, k_rec = jax.random.split(key)
    z0 = jnp.where(jax.random.bernoulli(k_init, 0.5, shape=(B, 1)), 1.0, -1.0).astype(x2.dtype)
    cues = jnp.concatenate([x2, z0], axis=1)
    clamp = jnp.concatenate([jnp.ones((m,), dtype=jnp.bool_), jnp.zeros((1,), dtype=jnp.bool_)])
    res = model.recall(cues, k_rec, clamp=clamp)
    return res.state[:, -1]


def complement_report(S: jax.Array, patterns: jax.Array) -> dict[str, int]:
    """Count final states matching a stored memory, its complement, or neither (D3)."""
    S2 = jnp.atleast_2d(jnp.asarray(S))
    Xi = jnp.atleast_2d(jnp.asarray(patterns))
    N = S2.shape[1]
    ov = (S2 @ Xi.T) / N
    pos = jnp.any(ov >= 1.0 - 1e-9, axis=1)
    neg = jnp.any(ov <= -1.0 + 1e-9, axis=1)
    n_pos = int(jnp.sum(pos))
    n_neg = int(jnp.sum(neg & (~pos)))
    n_other = int(S2.shape[0] - n_pos - n_neg)
    return {"memory": n_pos, "complement": n_neg, "neither": n_other}


def classify_onestep(
    W_vis: jax.Array,
    W_cls: jax.Array,
    v: jax.Array,
    beta: float | jax.Array,
    kind: str = "rect",
    n: int = 3,
    eps: float = 1.0,
) -> jax.Array:
    """Eq. 9 one-step recurrent update of classification units initialized at ``-eps``."""
    v2 = jnp.atleast_2d(jnp.asarray(v))
    Nc = W_cls.shape[1]
    vis_dot = v2 @ W_vis.T  # (B, K)
    cls_sum = jnp.sum(W_cls, axis=1)  # (K,)
    # For each class alpha: R_{b, mu, alpha} = vis_dot[b, mu] - eps * (cls_sum[mu] - W_cls[mu, alpha])
    R = vis_dot[:, :, None] - eps * (cls_sum[None, :, None] - W_cls[None, :, :])
    # Flipping x_alpha from -eps to +eps adds +eps * W_cls vs -eps * W_cls
    pos = _eval_F(R + eps * W_cls[None, :, :], kind, n)
    neg = _eval_F(R - eps * W_cls[None, :, :], kind, n)
    scores = beta * jnp.sum(pos - neg, axis=1)
    return jnp.tanh(scores)


def classify_feedforward(
    W_vis: jax.Array,
    W_cls: jax.Array,
    v: jax.Array,
    beta: float | jax.Array,
    kind: str = "rect",
    n: int = 3,
    T_scale: float | jax.Array | None = None,
) -> jax.Array:
    """Dual one-hidden-layer feedforward network (Eqs. 10-11, Decision D8).

    When ``T_scale`` is provided (MNIST training), evaluates ``(2n / T) * (x / T)^{n-1}``
    to prevent overflow at large ``n`` while matching ``beta = 1 / T^n``.
    """
    v2 = jnp.atleast_2d(jnp.asarray(v))
    pre = v2 @ W_vis.T  # (B, K)
    if T_scale is not None:
        h = (2.0 * float(n) / T_scale) * _eval_F(pre / T_scale, kind, n - 1)
        return jnp.tanh(h @ W_cls)
    h = 2.0 * beta * _eval_dF(pre, kind, n)
    return jnp.tanh(h @ W_cls)


def classify_settle(
    W_vis: jax.Array,
    W_cls: jax.Array,
    v: jax.Array,
    beta: float | jax.Array,
    kind: str = "rect",
    n: int = 3,
    steps: int = 5,
) -> jax.Array:
    """Multi-step settling of classification units with visible units clamped."""
    v2 = jnp.atleast_2d(jnp.asarray(v))
    B = v2.shape[0]
    Nc = W_cls.shape[1]
    vis_dot = v2 @ W_vis.T  # (B, K)

    def _step(c: jax.Array, _):
        cls_dot = c @ W_cls.T  # (B, K)
        R = vis_dot[:, :, None] + cls_dot[:, :, None] - c[:, None, :] * W_cls[None, :, :]
        pos = _eval_F(R + W_cls[None, :, :], kind, n)
        neg = _eval_F(R - W_cls[None, :, :], kind, n)
        return jnp.tanh(beta * jnp.sum(pos - neg, axis=1)), None

    c0 = -jnp.ones((B, Nc), dtype=v2.dtype)
    c_final, _ = jax.lax.scan(_step, c0, None, length=int(steps))
    return c_final