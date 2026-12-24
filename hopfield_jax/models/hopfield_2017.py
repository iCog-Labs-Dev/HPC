"""Demircigil et al. (2017) Exponential Dense Associative Memory (J. Stat. Phys., arXiv:1702.01929).

Implements F(x) = exp(beta * x) behind AssociativeMemory with overflow-safe max-shifted
updates (D13), three dynamics ("async", "parallel1", "parallel"), the Section 2.3 bridge
to the JKU softmax mixture, and Theorem 1.2's n-body tensor rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from hopfield_jax.core.dynamics import AsyncSpec, batch_recall
from hopfield_jax.core.interface import RecallResult


# --- Theory & bridge helpers ---


def rate_I(x: float | jax.Array) -> float:
    """Binary entropy rate ``I(x) = 0.5 * [(1+x) ln(1+x) + (1-x) ln(1-x)]`` with ``I(1) = ln 2``."""
    xv = float(x)
    if abs(xv) >= 1.0:
        return math.log(2.0)
    a = 1.0 + xv
    b = 1.0 - xv
    return 0.5 * (a * math.log(a) + b * math.log(b))


def alpha_bound(rho: float) -> float:
    """Theorem 1.3 proven exponential capacity rate ``I(1 - 2*rho) / 2``."""
    r = float(rho)
    if not (0.0 <= r < 0.5):
        raise ValueError(f"rho must be in [0, 0.5), got {rho}")
    return 0.5 * rate_I(1.0 - 2.0 * r)


def k_bound(N: int, rho: float) -> float:
    """Theorem 1.3 pattern count ``exp(alpha_bound(rho) * N)``."""
    return math.exp(alpha_bound(rho) * float(N))


def k_all_stable(N: int) -> float:
    """Remark 1.4 simultaneous fixed-point bound ``2^(N / 2)``."""
    return 2.0 ** (0.5 * float(N))


def mixture_closed_form(
    xi: jax.Array,
    S: jax.Array,
    beta: float | jax.Array,
    chunk_logits: int = 20_000_000,
) -> jax.Array:
    """Chunked softmax mixture ``softmax(beta * S @ xi.T) @ xi``."""
    xi_arr = jnp.asarray(xi)
    S2 = jnp.atleast_2d(jnp.asarray(S, dtype=xi_arr.dtype))
    b = jnp.asarray(beta, dtype=xi_arr.dtype)
    B = S2.shape[0]
    K = xi_arr.shape[0]
    chunk_B = max(1, int(chunk_logits) // max(1, K))
    if B <= chunk_B:
        w = jax.nn.softmax(b * (S2 @ xi_arr.T), axis=-1)
        return w @ xi_arr
    outs = []
    for start in range(0, B, chunk_B):
        s_chunk = S2[start : start + chunk_B]
        w = jax.nn.softmax(b * (s_chunk @ xi_arr.T), axis=-1)
        outs.append(w @ xi_arr)
    return jnp.concatenate(outs, axis=0)


def parallel_step_closed_form(
    xi: jax.Array,
    S: jax.Array,
    beta: float | jax.Array,
    clamp: jax.Array | None = None,
    chunk_logits: int = 20_000_000,
) -> tuple[jax.Array, jax.Array]:
    """Closed-form parallel step ``sign(o - S * tanh(beta))`` with tie-keep (D1).

    Returns ``(new_S, mixture_o)``.
    """
    S2 = jnp.atleast_2d(jnp.asarray(S, dtype=xi.dtype))
    b = jnp.asarray(beta, dtype=xi.dtype)
    o = mixture_closed_form(xi, S2, b, chunk_logits=chunk_logits)
    gap = o - S2 * jnp.tanh(b)
    new_S = jnp.where(gap > 0.0, 1.0, jnp.where(gap < 0.0, -1.0, S2)).astype(S2.dtype)
    if clamp is not None:
        mask = jnp.asarray(clamp, dtype=jnp.bool_)
        new_S = jnp.where(mask[None, :], S2, new_S)
    return new_S, o


def tensor_rule_step(xi: jax.Array, S: jax.Array, n: int) -> jax.Array:
    """Theorem 1.2 n-body tensor rule ``sign sum_mu xi_i^mu (xi^mu . s / N)^{n-1}`` (self included)."""
    xi_arr = jnp.asarray(xi)
    S2 = jnp.atleast_2d(jnp.asarray(S, dtype=xi_arr.dtype))
    N = float(xi_arr.shape[1])
    scaled_ov = (S2 @ xi_arr.T) / N  # (B, K)
    h = (scaled_ov ** (int(n) - 1)) @ xi_arr  # (B, N)
    return jnp.where(h > 0.0, 1.0, jnp.where(h < 0.0, -1.0, S2)).astype(S2.dtype)


def tensor_capacity_constant(n: int) -> int:
    """Theorem 1.2 threshold constant ``c_n = 2 * (2n - 3)!!``."""
    k = 2 * int(n) - 3
    df = 1
    for v in range(k, 0, -2):
        df *= v
    return 2 * df


# --- Model class ---


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["xi", "beta"],
    meta_fields=[
        "dynamics",
        "default_max_sweeps",
        "default_max_parallel_steps",
        "chunk_logits",
        "exp_macs",
    ],
)
@dataclass(frozen=True)
class ExpDenseAM:
    """Demircigil et al. (2017) exponential dense associative memory registered as a JAX pytree."""

    xi: jax.Array
    beta: jax.Array
    dynamics: str = "async"
    default_max_sweeps: int = 20
    default_max_parallel_steps: int = 20
    chunk_logits: int = 20_000_000
    exp_macs: float = 8.0

    name: ClassVar[str] = "hopfield_2017"
    family: ClassVar[str] = "exp"
    jittable: ClassVar[bool] = True
    DEFAULT_TEST_CONFIG: ClassVar[dict[str, Any]] = {
        "model": {"name": "hopfield_2017", "beta": 1.0, "dynamics": "async"}
    }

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
        if self.dynamics == "async":
            return float(K * (self.exp_macs + 2.0))
        return float(2.0 * K + K * self.exp_macs / max(1, self.n_units))

    @classmethod
    def fit(cls, patterns: jax.Array, cfg: dict[str, Any]) -> ExpDenseAM:
        """Store ``(K, N)`` +/-1 patterns as ``xi`` (no learning)."""
        mcfg = cfg.get("model", {})
        rcfg = cfg.get("run", {})
        ccfg = cfg.get("cost", {})
        beta_val = float(mcfg.get("beta", 1.0))
        if beta_val <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta_val}")
        dynamics = str(mcfg.get("dynamics", "async"))
        if dynamics not in {"async", "parallel1", "parallel"}:
            raise ValueError(f"dynamics must be 'async', 'parallel1', or 'parallel', got {dynamics!r}")
        xi = jnp.array(patterns, copy=True)
        return cls(
            xi=xi,
            beta=jnp.asarray(beta_val, dtype=xi.dtype),
            dynamics=dynamics,
            default_max_sweeps=int(rcfg.get("max_sweeps", 20)),
            default_max_parallel_steps=int(rcfg.get("max_parallel_steps", 20)),
            chunk_logits=int(rcfg.get("chunk_logits", 20_000_000)),
            exp_macs=float(ccfg.get("exp_macs", 8.0)),
        )

    def site_gap(self, s: jax.Array, m: jax.Array, i: jax.Array) -> jax.Array:
        """Overflow-safe max-shifted site gap (sign identical to Eq. 1)."""
        col = self.xi[:, i]
        z = self.beta * (m - col * s[i])
        z = z - jnp.max(z)
        return jnp.sum(col * jnp.exp(z))

    def async_spec(self) -> AsyncSpec:
        """Return ``AsyncSpec`` for the shared asynchronous driver."""
        xi = self.xi
        return AsyncSpec(
            init_cache=lambda s: xi @ s,
            site_gap=self.site_gap,
            update_cache=lambda s, m, i, new_si: m + xi[:, i] * (new_si - s[i]),
        )

    def mixture(self, S: jax.Array) -> jax.Array:
        """Softmax mixture ``o = softmax(beta * S @ xi.T) @ xi``."""
        return mixture_closed_form(self.xi, S, self.beta, chunk_logits=self.chunk_logits)

    def parallel_step(self, S: jax.Array, clamp: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
        """Closed-form parallel update ``sign(o - S * tanh(beta))``."""
        return parallel_step_closed_form(
            self.xi, S, self.beta, clamp=clamp, chunk_logits=self.chunk_logits
        )

    def parallel_step_direct(self, S: jax.Array, clamp: jax.Array | None = None) -> jax.Array:
        """Definition-based per-unit shifted ``site_gap`` parallel step (for testing)."""
        S2 = jnp.atleast_2d(jnp.asarray(S, dtype=self.xi.dtype))
        N = self.n_units
        idx = jnp.arange(N)

        def _one_row(s: jax.Array) -> jax.Array:
            m = self.xi @ s
            gaps = jax.vmap(lambda i: self.site_gap(s, m, i))(idx)
            nxt = jnp.where(gaps > 0.0, 1.0, jnp.where(gaps < 0.0, -1.0, s)).astype(s.dtype)
            if clamp is not None:
                mask = jnp.asarray(clamp, dtype=jnp.bool_)
                nxt = jnp.where(mask, s, nxt)
            return nxt

        return jax.vmap(_one_row)(S2)

    def energy(self, s: jax.Array) -> jax.Array:
        """Overflow-safe log-energy ``-(1/beta) * logsumexp(beta * xi @ s)`` (Decision D13)."""
        s_arr = jnp.asarray(s, dtype=self.xi.dtype)
        return -jax.scipy.special.logsumexp(self.beta * (self.xi @ s_arr)) / self.beta

    def energy_paper(self, s: jax.Array) -> jax.Array:
        """Literal paper energy ``-sum exp(beta * xi @ s)`` (small-N tests only)."""
        s_arr = jnp.asarray(s, dtype=self.xi.dtype)
        return -jnp.sum(jnp.exp(self.beta * (self.xi @ s_arr)))

    def is_fixed_point(self, s: jax.Array) -> jax.Array:
        """Return True iff every unit has ``s_i * gap_i >= 0`` (same for all 3 dynamics)."""
        s_arr = jnp.asarray(s, dtype=self.xi.dtype)
        m = self.xi @ s_arr
        gaps = jax.vmap(lambda i: self.site_gap(s_arr, m, i))(jnp.arange(self.n_units))
        return jnp.all(s_arr * gaps >= 0.0)

    def is_fixed_point_batch(self, S: jax.Array) -> jax.Array:
        """Row-wise ``is_fixed_point`` as one chunked parallel step (a fixed point under async is fixed under parallel)."""
        S2 = jnp.atleast_2d(jnp.asarray(S, dtype=self.xi.dtype))
        nxt, _ = self.parallel_step(S2)
        return jnp.all(nxt == S2, axis=-1)

    def recall(
        self,
        cues: jax.Array,
        key: jax.Array,
        *,
        clamp: jax.Array | None = None,
        max_steps: int | None = None,
    ) -> RecallResult:
        """Run ``async``, ``parallel1``, or iterated ``parallel`` dynamics."""
        cues2 = jnp.atleast_2d(jnp.asarray(cues, dtype=self.xi.dtype))
        B = cues2.shape[0]

        if self.dynamics == "async":
            sweeps = self.default_max_sweeps if max_steps is None else int(max_steps)
            chunk = 64 if B * self.n_memories > 200_000 else None
            res = batch_recall(
                self.async_spec(), cues2, key, max_sweeps=sweeps, clamp=clamp, chunk=chunk
            )
            energies = jax.vmap(self.energy)(res.state)
            mix = self.mixture(res.state)
            return RecallResult(
                state=res.state,
                energy=energies,
                steps=res.steps,
                converged=res.converged,
                aux={"mixture": mix},
            )

        if self.dynamics == "parallel1":
            nxt, o = self.parallel_step(cues2, clamp=clamp)
            converged = jnp.all(nxt == cues2, axis=-1)
            energies = jax.vmap(self.energy)(nxt)
            return RecallResult(
                state=nxt,
                energy=energies,
                steps=jnp.ones((B,), dtype=jnp.int32),
                converged=converged,
                aux={"mixture": o},
            )

        # Iterated parallel updates with fixed-point stop and 2-cycle detection
        limit = self.default_max_parallel_steps if max_steps is None else int(max_steps)

        def _cond(carry):
            _cur, _prev, _prev2, step, conv, _o = carry
            return jnp.logical_and(jnp.logical_not(jnp.all(conv)), step < limit)

        def _body(carry):
            cur, prev, _prev2, step, conv, _o = carry
            nxt, o = self.parallel_step(cur, clamp=clamp)
            nxt = jnp.where(conv[:, None], cur, nxt)
            newly_conv = jnp.logical_or(conv, jnp.all(nxt == cur, axis=-1))
            return nxt, cur, prev, step + jnp.int32(1), newly_conv, o

        init_carry = (
            cues2,
            cues2,
            cues2,
            jnp.int32(0),
            jnp.zeros((B,), dtype=jnp.bool_),
            jnp.zeros_like(cues2),
        )
        final_s, prev_s, prev2_s, total_steps, conv, last_o = jax.lax.while_loop(
            _cond, _body, init_carry
        )
        period2 = jnp.logical_and(jnp.logical_not(conv), jnp.all(final_s == prev2_s, axis=-1))
        energies = jax.vmap(self.energy)(final_s)
        return RecallResult(
            state=final_s,
            energy=energies,
            steps=jnp.full((B,), total_steps, dtype=jnp.int32),
            converged=conv,
            aux={"mixture": last_o, "period2": period2},
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "N": self.n_units,
            "K": self.n_memories,
            "beta": float(self.beta),
            "dynamics": self.dynamics,
            "dtype": str(self.xi.dtype),
            "exp_macs": self.exp_macs,
        }
