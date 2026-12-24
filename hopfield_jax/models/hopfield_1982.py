"""Hopfield (1982) discrete binary associative memory (PNAS 79:2554-2558).

Implements Eqs. 1, 2, 7, 8, and 10 behind the shared AssociativeMemory protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from scipy import stats as scipy_stats

from hopfield_jax.core.dynamics import AsyncSpec, batch_recall
from hopfield_jax.core.interface import RecallResult


def hebbian_T(patterns: jax.Array, zero_diag: bool = True) -> jax.Array:
    """Compute Hebbian weight matrix ``T = Xi.T @ Xi`` (Eq. 2) with optional zero diagonal."""
    xi = jnp.asarray(patterns)
    if xi.ndim != 2:
        raise ValueError(f"patterns must have shape (K, N), got {xi.shape}")
    T = xi.T @ xi
    if zero_diag:
        T = T.at[jnp.diag_indices(T.shape[0])].set(0.0)
    return T


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["T", "bias"],
    meta_fields=["coding", "weight_norm", "default_max_sweeps"],
)
@dataclass(frozen=True)
class Hopfield1982:
    """Discrete binary Hopfield (1982) network registered as a JAX pytree."""

    T: jax.Array
    bias: jax.Array
    coding: str = "pm1"
    weight_norm: str = "none"
    default_max_sweeps: int = 50

    name: ClassVar[str] = "hopfield_1982"
    family: ClassVar[str] = "pairwise"
    jittable: ClassVar[bool] = True
    DEFAULT_TEST_CONFIG: ClassVar[dict[str, Any]] = {"model": {"name": "hopfield_1982"}}

    @property
    def n_units(self) -> int:
        return int(self.T.shape[0])

    @property
    def n_params(self) -> int:
        N = self.n_units
        return N * (N - 1) // 2

    def cost_per_update(self, K: int) -> float:
        return float(self.n_units)

    @classmethod
    def fit(cls, patterns: jax.Array, cfg: dict[str, Any]) -> Hopfield1982:
        """Store ``(K, N)`` +/-1 patterns via Hebbian outer products (Eq. 2)."""
        mcfg = cfg.get("model", {})
        rcfg = cfg.get("run", {})
        coding = str(mcfg.get("coding", "pm1"))
        weight_norm = str(mcfg.get("weight_norm", "none"))
        threshold = float(mcfg.get("threshold", 0.0))
        max_sweeps = int(rcfg.get("max_sweeps", 50))

        xi = jnp.asarray(patterns)
        N = xi.shape[1]
        T = hebbian_T(xi, zero_diag=True)
        if weight_norm == "N":
            T = T / float(N)
            threshold = threshold / float(N)

        if coding == "pm1":
            bias = jnp.zeros((N,), dtype=T.dtype)
        elif coding == "01":
            # Exact equivalence: sum_j T_ij V_j > U  <=>  sum_j T_ij s_j + (rowsum_i - 2U) > 0
            bias = jnp.sum(T, axis=1) - 2.0 * threshold
        else:
            raise ValueError(f"coding must be 'pm1' or '01', got {coding!r}")

        return cls(
            T=T,
            bias=bias,
            coding=coding,
            weight_norm=weight_norm,
            default_max_sweeps=max_sweeps,
        )

    @classmethod
    def from_weights(
        cls,
        T: jax.Array,
        bias: jax.Array | None = None,
        coding: str = "pm1",
        weight_norm: str = "none",
        default_max_sweeps: int = 50,
    ) -> Hopfield1982:
        """Construct a Hopfield1982 model directly from a weight matrix ``T (N, N)``."""
        T_arr = jnp.asarray(T)
        if T_arr.ndim != 2 or T_arr.shape[0] != T_arr.shape[1]:
            raise ValueError(f"T must be square (N, N), got {T_arr.shape}")
        b_arr = jnp.zeros((T_arr.shape[0],), dtype=T_arr.dtype) if bias is None else jnp.asarray(bias, dtype=T_arr.dtype)
        return cls(
            T=T_arr,
            bias=b_arr,
            coding=coding,
            weight_norm=weight_norm,
            default_max_sweeps=default_max_sweeps,
        )

    def field(self, s: jax.Array) -> jax.Array:
        """Compute local field ``T @ s`` for ``(N,)`` or ``(B, N)``."""
        s_arr = jnp.asarray(s)
        return s_arr @ self.T.T

    def energy(self, s: jax.Array) -> jax.Array:
        """Compute Lyapunov energy ``-0.5 * s @ T @ s - bias @ s`` (Eq. 7)."""
        s_arr = jnp.asarray(s)
        return -0.5 * jnp.dot(s_arr, self.T @ s_arr) - jnp.dot(self.bias, s_arr)

    def async_spec(self) -> AsyncSpec:
        """Return ``AsyncSpec`` for the shared asynchronous driver."""
        T = self.T
        bias = self.bias
        return AsyncSpec(
            init_cache=lambda s: T @ s,
            site_gap=lambda s, h, i: h[i] + bias[i],
            update_cache=lambda s, h, i, new_si: h + T[:, i] * (new_si - s[i]),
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
        cues2 = jnp.atleast_2d(jnp.asarray(cues, dtype=self.T.dtype))
        sweeps = self.default_max_sweeps if max_steps is None else int(max_steps)
        res = batch_recall(self.async_spec(), cues2, key, max_sweeps=sweeps, clamp=clamp)
        energies = jax.vmap(self.energy)(res.state)
        return RecallResult(
            state=res.state,
            energy=energies,
            steps=res.steps,
            converged=res.converged,
            aux={},
        )

    def is_fixed_point(self, s: jax.Array) -> jax.Array:
        """Return True iff every unit is stable under tie-keep (D1)."""
        s_arr = jnp.asarray(s, dtype=self.T.dtype)
        gap = self.T @ s_arr + self.bias
        return jnp.all(s_arr * gap >= 0.0)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "N": self.n_units,
            "coding": self.coding,
            "weight_norm": self.weight_norm,
        }


def noise_statistics(patterns: jax.Array, s: jax.Array) -> dict[str, float]:
    """Compute first-step signal and cross-talk noise statistics for stored pattern ``s``."""
    xi = jnp.asarray(patterns)
    s_arr = jnp.asarray(s)
    N = xi.shape[1]
    T = hebbian_T(xi, zero_diag=True)
    h = T @ s_arr
    aligned = h * s_arr
    signal = float(N - 1)
    crosstalk = aligned - signal
    return {
        "signal": signal,
        "crosstalk_mean": float(jnp.mean(crosstalk)),
        "crosstalk_var": float(jnp.var(crosstalk)),
        "crosstalk_std": float(jnp.std(crosstalk)),
        "bit_error_rate": float(jnp.mean(aligned < 0.0)),
    }


def p_error_theory(alpha: float) -> float:
    """Gaussian first-step single-bit error probability ``Phi(-1 / sqrt(alpha))`` (Eq. 10)."""
    if alpha <= 0.0:
        return 0.0
    return float(scipy_stats.norm.sf(1.0 / (alpha ** 0.5)))


def alpha_c_from_error(p: float) -> float:
    """Inverse of ``p_error_theory``: load ``alpha`` yielding bit-error probability ``p``."""
    z = float(scipy_stats.norm.isf(p))
    return 1.0 / (z * z)