"""Contract tests parametrized over every registered AssociativeMemory model."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import pytest

from hopfield_jax.core.interface import AssociativeMemory, RecallResult
from hopfield_jax.core.patterns import flip_bits, random_patterns, random_states
from hopfield_jax.core.utils import make_key
from hopfield_jax.models import build_model, default_test_config, list_models


@pytest.mark.parametrize("model_name", list_models())
def test_protocol_contract(model_name: str):
    N = 20
    pats = random_patterns(make_key(0, 1), K=1, N=N)
    pats_copy = jnp.array(pats, copy=True)
    try:
        model = build_model(default_test_config(model_name), pats)
    except ModuleNotFoundError as exc:
        pytest.skip(str(exc))

    assert isinstance(model, AssociativeMemory)
    assert jnp.array_equal(pats, pats_copy)
    assert model.n_units == N
    assert model.n_params > 0
    assert model.cost_per_update(1) > 0

    # Deterministic recall, jit == eager (when jittable)
    cues = flip_bits(make_key(0, 2), jnp.repeat(pats, 3, axis=0), 1)
    rk = make_key(0, 3)
    res_eager = model.recall(cues, rk)
    assert isinstance(res_eager, RecallResult)
    assert res_eager.state.shape == (3, N)
    assert res_eager.energy.shape == (3,)
    assert res_eager.steps.shape == (3,) and jnp.issubdtype(res_eager.steps.dtype, jnp.integer)
    assert res_eager.converged.shape == (3,) and res_eager.converged.dtype == jnp.bool_
    assert jnp.all((res_eager.state == 1.0) | (res_eager.state == -1.0))

    if getattr(model, "jittable", True):
        res_jit = jax.jit(lambda c, k: model.recall(c, k))(cues, rk)
        assert jnp.array_equal(res_eager.state, res_jit.state)

    # Single stored pattern recalled from 1 flipped bit
    assert bool(jnp.all(res_eager.converged))
    assert bool(jnp.all(res_eager.state == pats))

    # Stored pattern has lower energy than a random state
    rand_s = random_states(make_key(0, 4), 1, N)[0]
    assert float(model.energy(pats[0])) < float(model.energy(rand_s))

    # Clamping holds clamped units fixed
    clamp = jnp.zeros((N,), dtype=jnp.bool_).at[0].set(True)
    flipped_0 = pats[0].at[0].multiply(-1.0)
    res_cl = model.recall(flipped_0, rk, clamp=clamp)
    assert float(res_cl.state[0, 0]) == float(flipped_0[0])

    # describe() is JSON-serializable and includes family
    desc = model.describe()
    assert isinstance(json.dumps(desc), str)
    assert desc.get("family") in {"pairwise", "poly", "exp"}
