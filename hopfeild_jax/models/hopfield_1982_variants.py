"""Weight-matrix and dynamics variants from Hopfield (1982)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from hopfield_jax.core.dynamics import async_sweep
from hopfield_jax.models.hopfield_1982 import Hopfield1982, hebbian_T


def clipped(patterns: jax.Array) -> Hopfield1982:
    """Clipped synapses ``T_ij -> sign(T_ij)`` in ``{-1, 0, +1}``."""
    T = jnp.sign(hebbian_T(patterns, zero_diag=True))
    return Hopfield1982.from_weights(T)


def saturating(patterns: jax.Array, limit: int = 3) -> Hopfield1982:
    """Palimpsest storage: sequentially add memories while clipping ``T`` to ``[-limit, limit]``."""
    xi = jnp.asarray(patterns)
    N = xi.shape[1]
    lim = jnp.asarray(limit, dtype=xi.dtype)

    def _add_one(T: jax.Array, p: jax.Array):
        dT = jnp.outer(p, p).at[jnp.diag_indices(N)].set(0.0)
        return jnp.clip(T + dT, -lim, lim), None

    T_final, _ = jax.lax.scan(_add_one, jnp.zeros((N, N), dtype=xi.dtype), xi)
    return Hopfield1982.from_weights(T_final)


def one_way(patterns: jax.Array, delete_frac: float, key: jax.Array) -> Hopfield1982:
    """Convert a fraction ``delete_frac`` of unordered pairs ``{i, j}`` to one-directional."""
    T = hebbian_T(patterns, zero_diag=True)
    N = T.shape[0]
    k_sel, k_dir = jax.random.split(key)
    upper = jnp.triu(jnp.ones((N, N), dtype=jnp.bool_), k=1)
    make_oneway = jax.random.bernoulli(k_sel, delete_frac, shape=(N, N)) & upper
    keep_upper = jax.random.bernoulli(k_dir, 0.5, shape=(N, N))
    drop_upper = make_oneway & (~keep_upper)
    drop_lower = (make_oneway & keep_upper).T
    mask = ~(drop_upper | drop_lower)
    return Hopfield1982.from_weights(jnp.where(mask, T, 0.0))


def weight_damage(patterns: jax.Array, frac: float, key: jax.Array) -> Hopfield1982:
    """Symmetrically zero a random fraction ``frac`` of off-diagonal weights."""
    T = hebbian_T(patterns, zero_diag=True)
    N = T.shape[0]
    upper = jnp.triu(jax.random.bernoulli(key, 1.0 - frac, shape=(N, N)), k=1)
    sym_mask = upper | upper.T
    return Hopfield1982.from_weights(jnp.where(sym_mask, T, 0.0))


def asymmetric(patterns: jax.Array, eps: float, key: jax.Array) -> Hopfield1982:
    """Add random asymmetric perturbation ``eps * A`` to Hebbian ``T``."""
    T = hebbian_T(patterns, zero_diag=True)
    N = T.shape[0]
    A = jax.random.normal(key, shape=(N, N), dtype=T.dtype).at[jnp.diag_indices(N)].set(0.0)
    return Hopfield1982.from_weights(T + eps * A)


def sequence_T(patterns: jax.Array, A: float, cyclic: bool = False) -> Hopfield1982:
    """Temporal-sequence weights ``sum_mu xi^mu (xi^mu)^T + A sum_mu xi^{mu+1} (xi^mu)^T`` (Eq. 13)."""
    xi = jnp.asarray(patterns)
    N = xi.shape[1]
    T_sym = hebbian_T(xi, zero_diag=True)
    if cyclic:
        xi_next = jnp.roll(xi, shift=-1, axis=0)
        T_seq = xi_next.T @ xi
    else:
        T_seq = xi[1:].T @ xi[:-1]
    T_seq = T_seq.at[jnp.diag_indices(N)].set(0.0)
    return Hopfield1982.from_weights(T_sym + A * T_seq)


def partial_storage(patterns: jax.Array, k_each: int, key: jax.Array) -> Hopfield1982:
    """Store each memory on only a random subset of ``k_each`` neurons (Eq. 11)."""
    xi = jnp.asarray(patterns)
    K, N = xi.shape
    keys = jax.random.split(key, K)

    def _mask_row(k: jax.Array) -> jax.Array:
        idx = jax.random.permutation(k, N)[: int(k_each)]
        return jnp.zeros((N,), dtype=xi.dtype).at[idx].set(1.0)

    masks = jax.vmap(_mask_row)(keys)
    masked_xi = xi * masks
    return Hopfield1982.from_weights(hebbian_T(masked_xi, zero_diag=True))


def familiarity(model: Hopfield1982, s: jax.Array, key: jax.Array) -> jax.Array:
    """Count state changes during the first asynchronous sweep (low = familiar)."""
    spec = model.async_spec()
    s_arr = jnp.asarray(s, dtype=model.T.dtype)
    cache = spec.init_cache(s_arr)
    _, _, n_flips = async_sweep(spec, s_arr, cache, key)
    return n_flips


def glauber_recall(
    model: Hopfield1982,
    cues: jax.Array,
    temp: float,
    key: jax.Array,
    n_sweeps: int = 20,
) -> jax.Array:
    """Finite-temperature Glauber dynamics: ``P(s_i = +1) = sigmoid(2 * gap / temp)``."""
    cues2 = jnp.atleast_2d(jnp.asarray(cues, dtype=model.T.dtype))
    B, N = cues2.shape
    spec = model.async_spec()
    keys = jax.random.split(key, B)

    def _run_one(s0: jax.Array, k: jax.Array) -> jax.Array:
        sweep_keys = jax.random.split(k, int(n_sweeps))

        def _sweep(carry, sk):
            cur_s, cur_h = carry
            k_perm, k_unif = jax.random.split(sk)
            order = jax.random.permutation(k_perm, N)
            u_vals = jax.random.uniform(k_unif, shape=(N,), dtype=cur_s.dtype)

            def _site(c, inp):
                s_c, h_c = c
                i, u = inp
                gap = spec.site_gap(s_c, h_c, i)
                if temp <= 0.0:
                    new_si = jnp.where(gap > 0, 1.0, jnp.where(gap < 0, -1.0, s_c[i]))
                else:
                    p_plus = jax.nn.sigmoid(2.0 * gap / temp)
                    new_si = jnp.where(u < p_plus, 1.0, -1.0)
                new_si = new_si.astype(s_c.dtype)
                next_h = spec.update_cache(s_c, h_c, i, new_si)
                return (s_c.at[i].set(new_si), next_h), None

            (s_next, h_next), _ = jax.lax.scan(_site, (cur_s, cur_h), (order, u_vals))
            return (s_next, h_next), None

        (s_final, _), _ = jax.lax.scan(_sweep, (s0, spec.init_cache(s0)), sweep_keys)
        return s_final

    return jax.vmap(_run_one)(cues2, keys)