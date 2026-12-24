"""Censored capacity values, batched fixed-point checks and the failure-trend test."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.metrics import capacity_half_ex, capacity_stab_ex, fixed_point_flags
from hopfield_jax.core.patterns import random_patterns
from hopfield_jax.core.stats import censor_aware_growth_fit, decreasing_trend_test
from hopfield_jax.core.utils import make_key
from hopfield_jax.models.hopfield_2017 import ExpDenseAM


def test_capacity_stab_ex_statuses():
    ks = [2, 4, 8, 16]
    assert capacity_stab_ex(ks, [1.0, 1.0, 0.5, 0.0], 0.99)[1] == "crossed"
    v, st = capacity_stab_ex(ks, [1.0, 1.0, 1.0, 1.0], 0.99)
    assert st == "censored_high" and v == 16.0  # lower bound = grid maximum, not a capacity
    v, st = capacity_stab_ex(ks, [0.1, 0.1, 0.0, 0.0], 0.99)
    assert st == "never_stable" and math.isnan(v)
    assert capacity_half_ex(ks, [0.9, 0.8, 0.6, 0.55])[1] == "censored_high"
    assert capacity_half_ex(ks, [0.9, 0.7, 0.3, 0.1])[1] == "crossed"


def test_growth_fit_ignores_censored_points_and_flags_too_few():
    N = np.array([12, 16, 20, 24, 28, 32], dtype=float)
    K = np.exp(0.4 * N)
    full = censor_aware_growth_fit(N, K, [False] * 6, n_boot=50)
    assert full["preferred"] == "exponential" and full["n_used"] == 6
    # A cap flattens the last two points: with them excluded the exponential law is still recovered.
    K_cap = K.copy()
    K_cap[-2:] = K[3]
    capped = censor_aware_growth_fit(N, K_cap, [False] * 4 + [True] * 2, n_boot=50)
    assert capped["n_used"] == 4 and capped["n_censored"] == 2
    assert abs(capped["alpha_hat"] - 0.4) < 1e-9
    few = censor_aware_growth_fit(N, K_cap, [False] * 3 + [True] * 3, n_boot=50)
    assert few["preferred"] == "insufficient_uncensored_data"


def test_trend_test_zero_failures_is_supported_and_trends():
    zero = decreasing_trend_test([16, 20, 24, 28], [0, 0, 0, 0], [500] * 4)
    assert zero["supported"] and not zero["any_failures"]
    dec = decreasing_trend_test([16, 20, 24, 28], [60, 35, 12, 3], [500] * 4)
    assert dec["supported"] and dec["z"] < 0
    inc = decreasing_trend_test([16, 20, 24, 28], [3, 12, 35, 60], [500] * 4)
    assert not inc["supported"]
    flat = decreasing_trend_test([16, 20, 24, 28], [20, 21, 19, 20], [500] * 4)
    assert not flat["supported"]


def test_batch_fixed_point_equals_vmap_definition():
    import jax

    for K in (1, 5, 40):
        pats = random_patterns(make_key(7, K), K, 16, dtype=jnp.float64)
        m = ExpDenseAM.fit(pats, {"model": {"name": "hopfield_2017", "beta": 1.0}})
        probes = jnp.concatenate([pats, -pats, random_patterns(make_key(8, K), 20, 16, dtype=jnp.float64)])
        by_def = jax.vmap(m.is_fixed_point)(probes)
        assert jnp.array_equal(m.is_fixed_point_batch(probes), by_def)
        assert jnp.array_equal(fixed_point_flags(m, probes), by_def)
