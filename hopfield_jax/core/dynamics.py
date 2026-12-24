"""Model-independent asynchronous discrete driver and ODE integrators.

Contains no model-specific physics. Discrete models supply an ``AsyncSpec``;
continuous models (Hopfield 1984) supply a vector field ``rhs(u)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp

from hopfield_jax.core.interface import RecallResult


@dataclass(frozen=True)
class AsyncSpec:
    """Three pure functions defining a discrete model's asynchronous update rule."""

    init_cache: Callable[[jax.Array], jax.Array]
    site_gap: Callable[[jax.Array, jax.Array, jax.Array], jax.Array]
    update_cache: Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]


def async_sweep(
    spec: AsyncSpec,
    s: jax.Array,
    cache: jax.Array,
    key: jax.Array,
    clamp: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Visit every unit once in a random permutation (Decision D2) with tie-keep (D1).

    Returns:
        ``(new_s, new_cache, n_flips)`` where ``n_flips`` is an int32 scalar.
    """
    N = s.shape[0]
    order = jax.random.permutation(key, N)
    clamp_mask = jnp.zeros((N,), dtype=jnp.bool_) if clamp is None else jnp.asarray(clamp, dtype=jnp.bool_)

    def _body(carry: tuple[jax.Array, jax.Array, jax.Array], i: jax.Array):
        cur_s, cur_cache, flips = carry
        old_si = cur_s[i]
        gap = spec.site_gap(cur_s, cur_cache, i)
        proposed = jnp.where(gap > 0, 1.0, jnp.where(gap < 0, -1.0, old_si)).astype(cur_s.dtype)
        new_si = jnp.where(clamp_mask[i], old_si, proposed)
        changed = new_si != old_si
        next_s = cur_s.at[i].set(new_si)
        next_cache = jax.lax.cond(
            changed,
            lambda c: spec.update_cache(cur_s, c, i, new_si),
            lambda c: c,
            cur_cache,
        )
        return (next_s, next_cache, flips + changed.astype(jnp.int32)), None

    (final_s, final_cache, n_flips), _ = jax.lax.scan(
        _body, (s, cache, jnp.int32(0)), order
    )
    return final_s, final_cache, n_flips


def async_run(
    spec: AsyncSpec,
    s0: jax.Array,
    key: jax.Array,
    max_sweeps: int,
    clamp: jax.Array | None = None,
) -> RecallResult:
    """Run ``async_sweep`` until a zero-flip sweep (exact fixed point) or ``max_sweeps``.

    Note: ``energy`` is left as ``NaN`` and filled in by the calling model.
    """
    cache0 = spec.init_cache(s0)
    max_s = jnp.int32(max_sweeps)

    def _cond(carry):
        _s, _cache, sweep, converged, _key = carry
        return jnp.logical_and(jnp.logical_not(converged), sweep < max_s)

    def _step(carry):
        cur_s, cur_cache, sweep, _conv, k = carry
        k_next, k_sweep = jax.random.split(k)
        next_s, next_cache, n_flips = async_sweep(spec, cur_s, cur_cache, k_sweep, clamp)
        return next_s, next_cache, sweep + jnp.int32(1), n_flips == 0, k_next

    init = (s0, cache0, jnp.int32(0), jnp.bool_(False), key)
    final_s, _final_cache, sweeps, converged, _ = jax.lax.while_loop(_cond, _step, init)
    return RecallResult(
        state=final_s,
        energy=jnp.asarray(jnp.nan, dtype=s0.dtype),
        steps=sweeps,
        converged=converged,
        aux={},
    )


def batch_recall(
    spec: AsyncSpec,
    cues: jax.Array,
    key: jax.Array,
    max_sweeps: int,
    clamp: jax.Array | None = None,
    chunk: int | None = None,
) -> RecallResult:
    """Vectorized ``async_run`` over a batch of cues ``(B, N)`` with optional chunking."""
    cues2 = jnp.atleast_2d(jnp.asarray(cues))
    B = cues2.shape[0]
    keys = jax.random.split(key, B)

    def _run_one(s0: jax.Array, k: jax.Array) -> RecallResult:
        return async_run(spec, s0, k, max_sweeps=max_sweeps, clamp=clamp)

    if chunk is None or B <= chunk:
        return jax.vmap(_run_one)(cues2, keys)

    results = []
    for start in range(0, B, int(chunk)):
        end = min(start + int(chunk), B)
        results.append(jax.vmap(_run_one)(cues2[start:end], keys[start:end]))
    return RecallResult(
        state=jnp.concatenate([r.state for r in results], axis=0),
        energy=jnp.concatenate([r.energy for r in results], axis=0),
        steps=jnp.concatenate([r.steps for r in results], axis=0),
        converged=jnp.concatenate([r.converged for r in results], axis=0),
        aux={},
    )


def async_trajectory(
    spec: AsyncSpec,
    s0: jax.Array,
    key: jax.Array,
    n_sweeps: int,
    clamp: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run a fixed number of sweeps via ``lax.scan``, returning ``(states, flips_per_sweep)``."""
    cache0 = spec.init_cache(s0)
    keys = jax.random.split(key, int(n_sweeps))

    def _body(carry, k):
        cur_s, cur_cache = carry
        next_s, next_cache, n_flips = async_sweep(spec, cur_s, cur_cache, k, clamp)
        return (next_s, next_cache), (next_s, n_flips)

    _, (states, flips) = jax.lax.scan(_body, (s0, cache0), keys)
    return states, flips


def sync_step(field_fn: Callable[[jax.Array], jax.Array], s: jax.Array) -> jax.Array:
    """Perform one synchronous (parallel) update with tie-keep (D1)."""
    h = field_fn(s)
    return jnp.where(h > 0, 1.0, jnp.where(h < 0, -1.0, s)).astype(s.dtype)


def detect_cycle(
    field_fn: Callable[[jax.Array], jax.Array], s0: jax.Array, max_steps: int = 100
) -> tuple[int, int]:
    """Iterate ``sync_step`` in Python to detect cycle ``(period, transient)``."""
    seen: dict[bytes, int] = {}
    cur = jnp.asarray(s0)
    for t in range(int(max_steps)):
        sig = jax.device_get(cur).astype(jnp.int8).tobytes()
        if sig in seen:
            return t - seen[sig], seen[sig]
        seen[sig] = t
        cur = sync_step(field_fn, cur)
    return 0, int(max_steps)


# --- ODE integrators (used by Hopfield 1984) ---


def euler_step(f: Callable[[jax.Array], jax.Array], x: jax.Array, dt: jax.Array) -> jax.Array:
    """Explicit Euler step."""
    return x + dt * f(x)


def heun_step(f: Callable[[jax.Array], jax.Array], x: jax.Array, dt: jax.Array) -> jax.Array:
    """Explicit Heun (RK2) step."""
    k1 = f(x)
    k2 = f(x + dt * k1)
    return x + 0.5 * dt * (k1 + k2)


def rk4_step(f: Callable[[jax.Array], jax.Array], x: jax.Array, dt: jax.Array) -> jax.Array:
    """Classical 4th-order Runge-Kutta step."""
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def expeuler_step(
    f_drive: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    dt: jax.Array,
    tau: jax.Array | float = 1.0,
) -> jax.Array:
    """Exponential Euler step for ``dx/dt = -x/tau + drive(x)``.

    Exact for the linear leak term ``-x/tau``.
    """
    decay = jnp.exp(-dt / tau)
    return x * decay + (1.0 - decay) * tau * f_drive(x)


def get_integrator(name: str) -> Callable[..., jax.Array]:
    """Resolve static integrator name to step function."""
    table = {
        "euler": euler_step,
        "heun": heun_step,
        "rk4": rk4_step,
        "expeuler": expeuler_step,
    }
    if name not in table:
        raise ValueError(f"Unknown integrator {name!r}; expected one of {list(table)}")
    return table[name]


def run_to_equilibrium(
    f: Callable[[jax.Array], jax.Array],
    x0: jax.Array,
    dt: jax.Array | float,
    t_max: float,
    tol: float,
    integrator: str = "rk4",
    record: bool = False,
    tau: jax.Array | float = 1.0,
    f_drive: Callable[[jax.Array], jax.Array] | None = None,
) -> tuple[Any, ...]:
    """Integrate ``dx/dt = f(x)`` until ``max |f(x)| < tol`` or ``t >= t_max``.

    Returns:
        If ``record=False``: ``(x_final, steps, converged)``.
        If ``record=True``: ``(x_final, steps, converged, traj)`` via fixed ``lax.scan``.
    """
    step_fn = get_integrator(integrator)
    dt_arr = jnp.asarray(dt, dtype=x0.dtype)

    def _advance(x: jax.Array) -> jax.Array:
        if integrator == "expeuler":
            drive = f_drive if f_drive is not None else (lambda u: f(u) + u / tau)
            return expeuler_step(drive, x, dt_arr, tau=tau)
        return step_fn(f, x, dt_arr)

    if record:
        n_steps = max(1, int(jnp.ceil(t_max / float(dt))))

        def _scan_body(x, _):
            x_next = _advance(x)
            return x_next, x_next

        x_final, traj = jax.lax.scan(_scan_body, x0, None, length=n_steps)
        converged = jnp.max(jnp.abs(f(x_final))) < tol
        return x_final, jnp.int32(n_steps), converged, traj

    max_steps = jnp.maximum(jnp.int32(1), jnp.ceil(t_max / dt_arr).astype(jnp.int32))

    def _cond(carry):
        x, step, conv = carry
        return jnp.logical_and(jnp.logical_not(conv), step < max_steps)

    def _body(carry):
        x, step, _ = carry
        x_next = _advance(x)
        conv = jnp.max(jnp.abs(f(x_next))) < tol
        return x_next, step + jnp.int32(1), conv

    x_final, steps, converged = jax.lax.while_loop(
        _cond, _body, (x0, jnp.int32(0), jnp.bool_(False))
    )
    return x_final, steps, converged


def lyapunov_monotone(energies: jax.Array, tol: float = 1e-10) -> jax.Array:
    """Return True iff ``energies`` is non-increasing within ``tol``."""
    e = jnp.asarray(energies)
    diffs = jnp.diff(e)
    return jnp.all(diffs <= tol)