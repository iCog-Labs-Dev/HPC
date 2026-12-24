"""Pure JAX pattern generators, corruption operators, and coding adapters.

All patterns and states use samples-as-rows ``(K, N)`` or ``(B, N)`` with +/-1 float values.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def random_patterns(
    key: jax.Array, K: int, N: int, dtype: jnp.dtype = jnp.float64
) -> jax.Array:
    """Generate ``(K, N)`` i.i.d. fair +/-1 patterns."""
    bits = jax.random.bernoulli(key, 0.5, shape=(K, N))
    return jnp.where(bits, 1.0, -1.0).astype(dtype)


def biased_patterns(
    key: jax.Array, K: int, N: int, p_plus: float, dtype: jnp.dtype = jnp.float64
) -> jax.Array:
    """Generate ``(K, N)`` +/-1 patterns with ``P(+1) = p_plus``."""
    bits = jax.random.bernoulli(key, p_plus, shape=(K, N))
    return jnp.where(bits, 1.0, -1.0).astype(dtype)


def correlated_patterns(
    key: jax.Array, K: int, N: int, base: jax.Array, flip_prob: float
) -> jax.Array:
    """Generate ``(K, N)`` patterns by flipping each bit of ``base (N,)`` w.p. ``flip_prob``."""
    base = jnp.asarray(base)
    if base.shape != (N,):
        raise ValueError(f"base must have shape ({N},), got {base.shape}")
    flips = jax.random.bernoulli(key, flip_prob, shape=(K, N))
    signs = jnp.where(flips, -1.0, 1.0).astype(base.dtype)
    return base[None, :] * signs


def flip_bits(key: jax.Array, patterns: jax.Array, n_flip: int) -> jax.Array:
    """Flip exactly ``n_flip`` distinct random bits in each row of ``patterns (B, N)``."""
    x = jnp.asarray(patterns)
    squeeze = x.ndim == 1
    x2 = jnp.atleast_2d(x)
    B, N = x2.shape
    n_flip = int(n_flip)
    if not (0 <= n_flip <= N):
        raise ValueError(f"n_flip must be in [0, {N}], got {n_flip}")
    if n_flip == 0:
        return x
    keys = jax.random.split(key, B)

    def _flip_row(k: jax.Array, row: jax.Array) -> jax.Array:
        idx = jax.random.permutation(k, N)[:n_flip]
        return row.at[idx].multiply(-1.0)

    out = jax.vmap(_flip_row)(keys, x2)
    return out[0] if squeeze else out


def flip_fraction(key: jax.Array, patterns: jax.Array, frac: float) -> jax.Array:
    """Flip ``round(frac * N)`` distinct random bits per row."""
    N = patterns.shape[-1]
    n_flip = int(round(float(frac) * N))
    return flip_bits(key, patterns, n_flip)


def occlude(
    key: jax.Array, patterns: jax.Array, frac: float, fill: float = -1.0
) -> tuple[jax.Array, jax.Array]:
    """Hide a random ``frac`` of bits (replaced by ``fill``) and return ``(cues, known_mask)``.

    Args:
        key: PRNG key.
        patterns: Array of shape ``(B, N)`` or ``(N,)``.
        frac: Fraction of bits to occlude in ``[0, 1]``.
        fill: Value placed in occluded positions.

    Returns:
        ``cues`` of same shape as ``patterns`` and boolean ``known_mask`` (``True`` = known).
    """
    x = jnp.asarray(patterns)
    squeeze = x.ndim == 1
    x2 = jnp.atleast_2d(x)
    B, N = x2.shape
    n_hide = int(round(float(frac) * N))
    if not (0 <= n_hide <= N):
        raise ValueError(f"frac must yield n_hide in [0, {N}], got {n_hide}")
    keys = jax.random.split(key, B)

    def _occlude_row(k: jax.Array, row: jax.Array) -> tuple[jax.Array, jax.Array]:
        perm = jax.random.permutation(k, N)
        hide_idx = perm[:n_hide]
        known = jnp.ones((N,), dtype=jnp.bool_).at[hide_idx].set(False)
        cue = jnp.where(known, row, jnp.asarray(fill, dtype=row.dtype))
        return cue, known

    cues, masks = jax.vmap(_occlude_row)(keys, x2)
    if squeeze:
        return cues[0], masks[0]
    return cues, masks


def hamming_distance(a: jax.Array, b: jax.Array) -> jax.Array:
    """Compute Hamming distance between +/-1 arrays along the last axis."""
    a_arr = jnp.asarray(a)
    b_arr = jnp.asarray(b)
    N = a_arr.shape[-1]
    dots = jnp.sum(a_arr * b_arr, axis=-1)
    return jnp.round((N - dots) / 2.0).astype(jnp.int32)


def random_states(
    key: jax.Array, B: int, N: int, dtype: jnp.dtype = jnp.float64
) -> jax.Array:
    """Generate ``(B, N)`` uniform random +/-1 starting states."""
    return random_patterns(key, B, N, dtype=dtype)


def to_01(x: jax.Array) -> jax.Array:
    """Convert +/-1 array to {0, 1}."""
    x_arr = jnp.asarray(x)
    return ((x_arr + 1.0) * 0.5).astype(x_arr.dtype)


def from_01(x: jax.Array) -> jax.Array:
    """Convert {0, 1} array to +/-1."""
    x_arr = jnp.asarray(x)
    return (2.0 * x_arr - 1.0).astype(x_arr.dtype)


def occlude_square(
    key: jax.Array,
    patterns: jax.Array,
    side: int,
    shape: tuple[int, int] = (28, 28),
    fill: float = -1.0,
) -> tuple[jax.Array, jax.Array]:
    """Hide a random ``side x side`` square block per image, returning ``(cues, known_mask)``."""
    x = jnp.asarray(patterns)
    squeeze = x.ndim == 1
    x2 = jnp.atleast_2d(x)
    B, N = x2.shape
    H, W = int(shape[0]), int(shape[1])
    if H * W != N:
        raise ValueError(f"shape {shape} (product {H * W}) does not match pattern width {N}")
    s = int(side)
    if not (0 <= s <= min(H, W)):
        raise ValueError(f"side must be in [0, {min(H, W)}], got {s}")
    if s == 0:
        mask = jnp.ones((B, N), dtype=jnp.bool_)
        return (x2[0], mask[0]) if squeeze else (x2, mask)

    k_r, k_c = jax.random.split(key)
    r0 = jax.random.randint(k_r, (B,), 0, H - s + 1)
    c0 = jax.random.randint(k_c, (B,), 0, W - s + 1)
    rows = jnp.arange(H)[None, :, None]
    cols = jnp.arange(W)[None, None, :]
    in_r = (rows >= r0[:, None, None]) & (rows < (r0 + s)[:, None, None])
    in_c = (cols >= c0[:, None, None]) & (cols < (c0 + s)[:, None, None])
    known = ~(in_r & in_c).reshape(B, N)
    cues = jnp.where(known, x2, jnp.asarray(fill, dtype=x2.dtype))
    if squeeze:
        return cues[0], known[0]
    return cues, known
