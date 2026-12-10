"""Shared deterministic fixtures and pytest configuration for hopfield_jax."""

from __future__ import annotations

import pytest

from hopfield_jax.core.data import synthetic_digits
from hopfield_jax.core.patterns import random_patterns
from hopfield_jax.core.utils import make_key, set_x64
from hopfield_jax.models import build_model, list_models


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
    configs = {
        "hopfield_1982": {"model": {"name": "hopfield_1982"}},
        "hopfield_1984": {"model": {"name": "hopfield_1984", "lam": 20.0}},
        "hopfield_2016": {"model": {"name": "hopfield_2016", "n": 3, "energy": "power"}},
    }
    return {name: build_model(configs[name], small_patterns) for name in list_models()}


@pytest.fixture
def synthetic_mnist():
    x_tr, y_tr = synthetic_digits(make_key(10, 1), n_per_class=20, noise=0.1)
    x_te, y_te = synthetic_digits(make_key(10, 2), n_per_class=10, noise=0.1)
    return x_tr, y_tr, x_te, y_te