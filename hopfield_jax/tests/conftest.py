"""Shared deterministic fixtures and pytest configuration for hopfield_jax."""

from __future__ import annotations

import pytest

from hopfield_jax.core.data import synthetic_digits
from hopfield_jax.core.patterns import random_patterns
from hopfield_jax.core.utils import make_key, set_x64
from hopfield_jax.models import build_model, default_test_config, list_models


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: statistical paper-claim tests")


@pytest.fixture(scope="session", autouse=True)
def x64() -> None:
    """Enable 64-bit floating point for exact-identity tests."""
    set_x64(True)


@pytest.fixture
def key():
    return make_key(0)


@pytest.fixture
def small_patterns(key):
    return random_patterns(key, K=5, N=40)


@pytest.fixture
def tiny_net_1982(key):
    pats = random_patterns(key, K=2, N=20)
    return build_model({"model": {"name": "hopfield_1982"}}, pats), pats


@pytest.fixture
def all_models(small_patterns):
    out = {}
    for name in list_models():
        try:
            out[name] = build_model(default_test_config(name), small_patterns)
        except ModuleNotFoundError:
            continue
    return out


@pytest.fixture
def synthetic_mnist():
    x_all, y_all = synthetic_digits(make_key(10, 1), n_per_class=30, noise=0.1)
    x_all = x_all.reshape(10, 30, -1)
    y_all = y_all.reshape(10, 30)
    x_tr = x_all[:, :20, :].reshape(-1, x_all.shape[-1])
    y_tr = y_all[:, :20].reshape(-1)
    x_te = x_all[:, 20:, :].reshape(-1, x_all.shape[-1])
    y_te = y_all[:, 20:].reshape(-1)
    return x_tr, y_tr, x_te, y_te