"""Hopfield (1984) paper-specific analyses: Fig. 3, ring oscillator, spiking SDE, lag, heterogeneity."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize

from hopfield_jax.core.dynamics import run_to_equilibrium
from hopfield_jax.models.hopfield_1984 import Hopfield1984, _gain_fn


def two_neuron_energy_grid(lam: float = 1.4, n_grid: int = 81) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Fig. 3 energy surface for ``T = [[0, 1], [1, 0]]``, ``R = 1``, atan gain."""
    T = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    model = Hopfield1984(
        T=T,
        I=jnp.zeros(2, dtype=jnp.float64),
        R=jnp.ones(2, dtype=jnp.float64),
        C=jnp.ones(2, dtype=jnp.float64),
        lam=jnp.asarray(lam, dtype=jnp.float64),
        gain="atan",
    )
    vals = np.linspace(-0.98, 0.98, n_grid)
    V1, V2 = np.meshgrid(vals, vals, indexing="xy")
    pts = jnp.stack([jnp.asarray(V1.ravel()), jnp.asarray(V2.ravel())], axis=-1)
    E = np.asarray(jax.vmap(model.energy)(pts)).reshape(V1.shape)
    return V1, V2, E


def two_neuron_equilibria(lam: float = 1.4) -> list[dict[str, object]]:
    """Find roots of ``V = g(lam * T @ V)`` for the 2-neuron system and classify stability."""
    T = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    model = Hopfield1984(
        T=T,
        I=jnp.zeros(2, dtype=jnp.float64),
        R=jnp.ones(2, dtype=jnp.float64),
        C=jnp.ones(2, dtype=jnp.float64),
        lam=jnp.asarray(lam, dtype=jnp.float64),
        gain="atan",
    )
    roots = []
    # Origin is always an equilibrium
    for guess in [(0.0, 0.0), (0.6, 0.6), (-0.6, -0.6)]:
        sol = optimize.root(
            lambda v: v - np.asarray(model.g(lam * (np.array([[0.0, 1.0], [1.0, 0.0]]) @ v))),
            np.array(guess, dtype=np.float64),
            tol=1e-12,
        )
        if not sol.success:
            continue
        v = sol.x
        if any(np.linalg.norm(v - r["V"]) < 1e-5 for r in roots):
            continue
        u = model.g_inv(jnp.asarray(v)) / lam
        eigs = np.linalg.eigvals(np.asarray(model.jacobian(u)))
        roots.append(
            {
                "V": v,
                "E": float(model.energy(jnp.asarray(v))),
                "eigenvalues": eigs,
                "stable": bool(np.all(np.real(eigs) < 0)),
            }
        )
    return roots


def ring_oscillator(k: float, n: int = 3) -> jax.Array:
    """Inhibitory ring matrix ``T_{i, i-1} = -k``."""
    T = jnp.zeros((n, n), dtype=jnp.float64)
    for i in range(n):
        T = T.at[i, (i - 1) % n].set(-k)
    return T


def hopf_threshold(k: float) -> float:
    """Analytic Hopf bifurcation threshold ``lam_H = 2 / k`` for the 3-neuron inhibitory ring."""
    return 2.0 / float(k)


def simulate_ring(
    k: float, lam: float, t_max: float = 100.0, dt: float = 0.05
) -> tuple[jax.Array, bool]:
    """Integrate the 3-neuron inhibitory ring and detect sustained oscillation."""
    T = ring_oscillator(k, n=3)
    model = Hopfield1984(
        T=T,
        I=jnp.zeros(3, dtype=jnp.float64),
        R=jnp.ones(3, dtype=jnp.float64),
        C=jnp.ones(3, dtype=jnp.float64),
        lam=jnp.asarray(lam, dtype=jnp.float64),
        gain="atan",
    )
    u0 = jnp.array([0.1, -0.05, 0.02], dtype=jnp.float64)
    _, _, _, traj = run_to_equilibrium(model.rhs, u0, dt=dt, t_max=t_max, tol=1e-9, integrator="rk4", record=True)
    tail = traj[len(traj) // 2 :]
    amp = float(jnp.max(jnp.abs(tail)) - jnp.min(jnp.abs(tail)))
    return traj, amp > 1e-2


def add_self_connection(T: jax.Array, d: float) -> jax.Array:
    """Return ``T + d * I``."""
    return T + d * jnp.eye(T.shape[0], dtype=T.dtype)


def perturb_asymmetric(T: jax.Array, eps: float, key: jax.Array) -> jax.Array:
    """Add random asymmetric perturbation ``eps * A`` (zero diagonal)."""
    N = T.shape[0]
    A = jax.random.normal(key, shape=(N, N), dtype=T.dtype).at[jnp.diag_indices(N)].set(0.0)
    return T + eps * A


def heterogeneous(
    model: Hopfield1984, sigma_R: float, sigma_C: float, key: jax.Array
) -> Hopfield1984:
    """Draw log-normal per-neuron ``R_i`` and ``C_i``."""
    kR, kC = jax.random.split(key)
    N = model.n_units
    R = jnp.exp(sigma_R * jax.random.normal(kR, shape=(N,), dtype=model.T.dtype))
    C = jnp.exp(sigma_C * jax.random.normal(kC, shape=(N,), dtype=model.T.dtype))
    return replace(model, R=R, C=C)


def amplifier_lag_rhs(model: Hopfield1984, rho: float):
    """Return 2N-dimensional ``rhs(z)`` for ``z = concat([u, V])`` with amplifier lag ``rho * RC``."""
    N = model.n_units
    tau_amp = rho * model.R * model.C

    def _rhs(z: jax.Array) -> jax.Array:
        u, V = z[:N], z[N:]
        du = (model.T @ V - u / model.R + model.I) / model.C
        dV = (model.output(u) - V) / tau_amp
        return jnp.concatenate([du, dV], axis=0)

    return _rhs


def spiking_sde(
    T: jax.Array,
    lam: float,
    V0: float,
    F_rate: float,
    C: float,
    R: float,
    key: jax.Array,
    t_max: float = 20.0,
    dt: float = 0.01,
    u0: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Action-potential SDE (Eqs. 15-16 with errata applied) via Euler-Maruyama.

    Drift: ``(V0 * F / C) * T @ g(u) - u / (R * C)``.
    Diffusion covariance: ``D_ij = (V0^2 * F / C^2) * sum_k g(u_k) T_ik T_jk``
    using 0/1 firing probability ``g01(u) = 0.5 * (1 + atan(lam * u))``.
    """
    T_arr = jnp.asarray(T)
    N = T_arr.shape[0]
    n_steps = max(1, int(round(t_max / dt)))
    u_init = jnp.zeros((N,), dtype=T_arr.dtype) if u0 is None else jnp.asarray(u0, dtype=T_arr.dtype)
    keys = jax.random.split(key, n_steps)
    sqrt_dt = jnp.sqrt(jnp.asarray(dt, dtype=T_arr.dtype))

    def _step(u: jax.Array, k: jax.Array):
        g_val = 0.5 * (1.0 + _gain_fn("atan", lam * u))
        drift = (V0 * F_rate / C) * (T_arr @ g_val) - u / (R * C)
        z = jax.random.normal(k, shape=(N,), dtype=T_arr.dtype)
        # Exact factorization of D = B @ B.T where B_ik = (V0 * sqrt(F) / C) * T_ik * sqrt(g_k)
        noise = (V0 * jnp.sqrt(F_rate) / C) * (T_arr @ (jnp.sqrt(jnp.maximum(g_val, 0.0)) * z))
        u_next = u + dt * drift + sqrt_dt * noise
        return u_next, (u_next, g_val)

    _, (traj_u, traj_g) = jax.lax.scan(_step, u_init, keys)
    return traj_u, jnp.mean(traj_g, axis=0)


def noise_escape(
    model: Hopfield1984,
    cue: jax.Array,
    noise_std: float,
    key: jax.Array,
    t_max: float = 50.0,
    dt: float = 0.05,
) -> jax.Array:
    """Euler-Maruyama integration with additive Gaussian noise on ``u``."""
    u0 = model.init_state(cue)
    n_steps = max(1, int(round(t_max / dt)))
    keys = jax.random.split(key, n_steps)
    sqrt_dt = jnp.sqrt(jnp.asarray(dt, dtype=model.T.dtype))

    def _step(u: jax.Array, k: jax.Array):
        z = jax.random.normal(k, shape=u.shape, dtype=u.dtype)
        u_next = u + dt * model.rhs(u) + noise_std * sqrt_dt * z
        return u_next, None

    u_final, _ = jax.lax.scan(_step, u0, keys)
    return model.output(u_final)


def energy_along_trajectory(model: Hopfield1984, traj_u: jax.Array) -> jax.Array:
    """Evaluate ``E(V(t))`` along a recorded trajectory of potentials ``(T, N)``."""
    return jax.vmap(lambda u: model.energy(model.output(u)))(traj_u)