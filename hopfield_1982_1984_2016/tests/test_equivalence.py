import numpy as np
import pytest
from hfcompare import (HopfieldClassical, DenseAssociativeMemory, HopfieldGraded,
                       random_patterns, flip_pixels, overlap)


def test_dense_n2_field_has_the_sign_of_the_hebbian_field():
    """Dense n=2 (poly) is the 1982 rule: field_dense = 4 N * field_classical."""
    P = random_patterns(7, 40, rng=0)
    cl, de = HopfieldClassical(P), DenseAssociativeMemory(P, n=2)
    rng = np.random.default_rng(1)
    for _ in range(20):
        s = rng.choice([-1.0, 1.0], size=40)
        # sum_mu 4 xi_i s_mu / N^2 = 4 N (T s)_i / N^2 = (4 / N) (T s)_i
        assert np.allclose(de.field(s), 4.0 / 40 * cl.field(s), atol=1e-12)


def test_dense_n2_energy_relation():
    """E_dense = 2 N E_classical - P N / N^2 (with the 1/N^2 scaling inside F)."""
    P = random_patterns(5, 30, rng=2)
    N, Pn = 30, 5
    cl, de = HopfieldClassical(P), DenseAssociativeMemory(P, n=2)
    rng = np.random.default_rng(3)
    for _ in range(10):
        s = rng.choice([-1.0, 1.0], size=N)
        expected = (2 * N * cl.energy(s) - Pn * N) / N ** 2
        assert de.energy(s) == pytest.approx(expected, abs=1e-9)


def test_dense_and_classical_runs_agree_for_n2():
    P = random_patterns(5, 60, rng=4)
    cl, de = HopfieldClassical(P), DenseAssociativeMemory(P, n=2)
    x = flip_pixels(P[0], 0.1, rng=5)
    a = cl.run(x, rng=7)[0]
    b = de.run(x, rng=7)[0]
    assert np.array_equal(a, b)
