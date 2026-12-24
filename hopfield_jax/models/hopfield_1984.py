"""Hopfield (1984) continuous graded-response neural network (PNAS 81:3088-3092).

Implements Eq. 5 (RC charging ODE), Eq. 11/14 (corrected Lyapunov energy with -I.V),
Eq. 13 (gain scaling), and stable-state correspondence with Hopfield 1982.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from hopfield_jax.core.dynamics import run_to_equilibrium
from hopfield_jax.core.interface import RecallResult

_CLIP_EPS = 1e-12


def _gain_fn(gain: str, x: jax.Array) -> jax.Array:
    if gain == "atan":
        return (2.0 / jnp.pi) * jnp.arctan(0.5 * jnp.pi * x)
    if gain == "tanh":
        return jnp.tanh(x)
    raise ValueError(f"Unknown gain {gain!r}; expected 'atan' or 'tanh'")


def _gain_deriv(gain: str, x: jax.Array) -> jax.Array:
    if gain == "atan":
        z = 0.5 * jnp.pi * x
        return 1.0 / (1.0 + z * z)
    if gain == "tanh":
        t = jnp.tanh(x)
        return 1.0 - t * t
    raise ValueError(f"Unknown gain {gain!r}; expected 'atan' or 'tanh'")


def _gain_inv(gain: str, V: jax.Array) -> jax.Array:
    Vc = jnp.clip(V, -(1.0 - _CLIP_EPS), 1.0 - _CLIP_EPS)
    if gain == "atan":
        return (2.0 / jnp.pi) * jnp.tan(0.5 * jnp.pi * Vc)
    if gain == "tanh":
        return jnp.arctanh(Vc)
    raise ValueError(f"Unknown gain {gain!r}; expected 'atan' or 'tanh'")


def _gain_integral(gain: str, V: jax.Array, lam: jax.Array) -> jax.Array:
    Vc = jnp.clip(V, -(1.0 - _CLIP_EPS), 1.0 - _CLIP_EPS)
    if gain == "atan":
        return -(4.0 / (jnp.pi * jnp.pi * lam)) * jnp.log(jnp.cos(0.5 * jnp.pi * Vc))
    if gain == "tanh":
        return (1.0 / lam) * (Vc * jnp.arctanh(Vc) + 0.5 * jnp.log1p(-Vc * Vc))
    raise ValueError(f"Unknown gain {gain!r}; expected 'atan' or 'tanh'")


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["T", "I", "R", "C", "lam"],
    meta_fields=[
        "gain",
        "integrator",
        "dt",
        "tol",
        "t_max",
        "init_mode",
        "kappa",
        "input_scale",
    ],
)
@dataclass(frozen=True)
class Hopfield1984:
    """Continuous graded-response Hopfield (1984) network registered as a JAX pytree."""

    T: jax.Array
    I: jax.Array
    R: jax.Array
    C: jax.Array
    lam: jax.Array
    gain: str = "atan"
    integrator: str = "rk4"
    dt: float | None = None
    tol: float = 1e-6
    t_max: float = 200.0
    init_mode: str = "state"
    kappa: float = 0.5
    input_scale: float = 0.5

    name: ClassVar[str] = "hopfield_1984"
    family: ClassVar[str] = "pairwise"
    jittable: ClassVar[bool] = True
    DEFAULT_TEST_CONFIG: ClassVar[dict[str, Any]] = {"model": {"name": "hopfield_1984", "lam": 20.0}}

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
    def fit(cls, patterns: jax.Array, cfg: dict[str, Any]) -> Hopfield1984:
        """Store ``(K, N)`` +/-1 patterns in ``T = (Xi.T @ Xi - K I) / N`` (D6)."""
        mcfg = cfg.get("model", {})
        rcfg = cfg.get("run", {})
        xi = jnp.asarray(patterns)
        N = xi.shape[1]
        dtype = xi.dtype
        T = (xi.T @ xi).at[jnp.diag_indices(N)].set(0.0)
        if str(mcfg.get("weight_norm", "N")) == "N":
            T = T / float(N)

        R_val = mcfg.get("R", 1.0)
        C_val = mcfg.get("C", 1.0)
        R = jnp.broadcast_to(jnp.asarray(R_val, dtype=dtype), (N,))
        C = jnp.broadcast_to(jnp.asarray(C_val, dtype=dtype), (N,))
        I_vec = jnp.zeros((N,), dtype=dtype)
        lam = jnp.asarray(float(mcfg.get("lam", 20.0)), dtype=dtype)

        init_cfg = mcfg.get("init", {})
        dt_raw = rcfg.get("dt", "auto")
        dt = None if dt_raw == "auto" or dt_raw is None else float(dt_raw)

        return cls(
            T=T,
            I=I_vec,
            R=R,
            C=C,
            lam=lam,
            gain=str(mcfg.get("gain", "atan")),
            integrator=str(rcfg.get("integrator", "rk4")),
            dt=dt,
            tol=float(rcfg.get("tol", 1e-6)),
            t_max=float(rcfg.get("t_max", 200.0)),
            init_mode=str(init_cfg.get("mode", "state")),
            kappa=float(init_cfg.get("kappa", 0.5)),
            input_scale=float(init_cfg.get("input_scale", 0.5)),
        )

    def g(self, x: jax.Array) -> jax.Array:
        """Sigmoid input-output relation with ``g'(0) = 1``."""
        return _gain_fn(self.gain, x)

    def g_inv(self, V: jax.Array) -> jax.Array:
        """Inverse sigmoid ``g^{-1}(V)`` with boundary clipping."""
        return _gain_inv(self.gain, V)

    def integral_term(self, V: jax.Array) -> jax.Array:
        """Closed-form ``(1/lam) * int_0^V g^{-1}(v) dv`` (Eq. 14)."""
        return _gain_integral(self.gain, V, self.lam)

    def output(self, u: jax.Array) -> jax.Array:
        """Neuron outputs ``V = g(lam * u)`` (Eq. 13)."""
        return self.g(self.lam * u)

    def rhs(self, u: jax.Array) -> jax.Array:
        """RC charging dynamics ``du/dt = (T @ V - u/R + I) / C`` (Eq. 5)."""
        return (self.T @ self.output(u) - u / self.R + self.I) / self.C

    def energy(self, V: jax.Array) -> jax.Array:
        """Lyapunov energy ``-0.5 V@T@V - I@V + sum(integral_term(V)/R)`` (Eq. 7/11 corrected)."""
        V_arr = jnp.asarray(V, dtype=self.T.dtype)
        return (
            -0.5 * jnp.dot(V_arr, self.T @ V_arr)
            - jnp.dot(self.I, V_arr)
            + jnp.sum(self.integral_term(V_arr) / self.R)
        )

    def jacobian(self, u: jax.Array) -> jax.Array:
        """Analytic Jacobian ``d(rhs)/du`` of shape ``(N, N)``."""
        gp = self.lam * _gain_deriv(self.gain, self.lam * u)
        J = self.T * gp[None, :] - jnp.diag(1.0 / self.R)
        return J / self.C[:, None]

    def lam_critical(self) -> jax.Array:
        """Critical gain ``1 / (R_0 * lam_max(T))`` where the origin loses stability."""
        eigvals = jnp.linalg.eigvalsh(self.T)
        lam_max = jnp.maximum(jnp.max(eigvals), 1e-12)
        return 1.0 / (self.R[0] * lam_max)

    def suggest_dt(self, safety: float = 0.2) -> jax.Array:
        """Explicit-Euler stability step size bound."""
        opnorm = jnp.linalg.norm(self.T, ord=2)
        denom = jnp.max(1.0 / self.R) + self.lam * opnorm
        return safety * 2.0 * jnp.min(self.C) / jnp.maximum(denom, 1e-12)

    def init_state(
        self, cue: jax.Array, mode: str | None = None, kappa: float | None = None
    ) -> jax.Array:
        """Map a +/-1 cue to initial potential ``u0`` (Decision D7)."""
        m = self.init_mode if mode is None else mode
        k = self.kappa if kappa is None else kappa
        cue_arr = jnp.asarray(cue, dtype=self.T.dtype)
        if m == "state":
            return self.g_inv(k * cue_arr) / self.lam
        if m == "input":
            return self.input_scale * cue_arr
        raise ValueError(f"Unknown init mode {m!r}; expected 'state' or 'input'")

    def recall(
        self,
        cues: jax.Array,
        key: jax.Array,
        *,
        clamp: jax.Array | None = None,
        max_steps: int | None = None,
    ) -> RecallResult:
        """Integrate Eq. 5 to equilibrium for a batch of cues ``(B, N)``."""
        cues2 = jnp.atleast_2d(jnp.asarray(cues, dtype=self.T.dtype))
        dt = self.suggest_dt() if self.dt is None else jnp.asarray(self.dt, dtype=self.T.dtype)
        t_max = self.t_max if max_steps is None else float(max_steps) * float(dt)
        clamp_mask = (
            None if clamp is None else jnp.asarray(clamp, dtype=jnp.bool_)
        )

        def _rhs_clamped(u: jax.Array) -> jax.Array:
            du = self.rhs(u)
            if clamp_mask is not None:
                du = jnp.where(clamp_mask, 0.0, du)
            return du

        def _run_one(cue: jax.Array):
            u0 = self.init_state(cue)
            if clamp_mask is not None:
                u_clamped = self.g_inv(cue) / self.lam
                u0 = jnp.where(clamp_mask, u_clamped, u0)
            u_final, steps, conv = run_to_equilibrium(
                _rhs_clamped,
                u0,
                dt=dt,
                t_max=t_max,
                tol=self.tol,
                integrator=self.integrator,
                record=False,
                tau=self.R * self.C,
            )
            V_final = self.output(u_final)
            state = jnp.where(V_final >= 0.0, 1.0, -1.0).astype(self.T.dtype)
            if clamp_mask is not None:
                state = jnp.where(clamp_mask, cue, state)
            en = self.energy(V_final)
            return state, en, steps, conv, V_final, u_final

        states, energies, steps, conv, Vs, us = jax.vmap(_run_one)(cues2)
        return RecallResult(
            state=states,
            energy=energies,
            steps=steps,
            converged=conv,
            aux={"V": Vs, "u": us},
        )

    def is_fixed_point(self, s: jax.Array) -> jax.Array:
        """Discretized high-gain corner stability check ``all(s * (T @ s) >= 0)``."""
        s_arr = jnp.asarray(s, dtype=self.T.dtype)
        return jnp.all(s_arr * (self.T @ s_arr + self.I) >= 0.0)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "N": self.n_units,
            "gain": self.gain,
            "lam": float(self.lam),
            "integrator": self.integrator,
            "dt": self.dt,
            "tol": self.tol,
            "init": {"mode": self.init_mode, "kappa": self.kappa},
        }


def corner_agreement(
    model_1984: Hopfield1984,
    model_1982: Any,
    cues: jax.Array,
    key: jax.Array,
) -> float:
    """Fraction of cues where 1984 and 1982 land on the same corner or its complement."""
    r84 = model_1984.recall(cues, key)
    r82 = model_1982.recall(cues, key)
    same = jnp.logical_or(
        jnp.all(r84.state == r82.state, axis=-1),
        jnp.all(r84.state == -r82.state, axis=-1),
    )
    return float(jnp.mean(same))


def stable_state_correspondence(T: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Enumerate all ``2^N`` corners for small ``N`` and return stable corner masks for 1984 and 1982."""
    T_arr = jnp.asarray(T)
    N = T_arr.shape[0]
    ints = jnp.arange(2**N, dtype=jnp.int32)[:, None]
    bits = (ints >> jnp.arange(N, dtype=jnp.int32)[None, :]) & 1
    corners = jnp.where(bits == 1, 1.0, -1.0).astype(T_arr.dtype)
    fields = corners @ T_arr.T
    stable = jnp.all(corners * fields >= 0.0, axis=-1)
    return corners, stable


def displacement_law(lam: jax.Array | float, u: jax.Array | float) -> jax.Array:
    """Asymptotic inward displacement ``1 - |V| ~ 4 / (pi^2 * lam * |u|)`` for atan gain."""
    return 4.0 / (jnp.pi * jnp.pi * jnp.asarray(lam) * jnp.maximum(jnp.abs(u), 1e-12))