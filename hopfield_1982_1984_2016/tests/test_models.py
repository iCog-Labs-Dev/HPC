import numpy as np
from hfcompare import (HopfieldClassical, HopfieldGraded, DenseAssociativeMemory,
                       random_patterns, flip_pixels, overlap, make_retriever)


def test_energy_never_increases_classical():
    P = random_patterns(5, 50, rng=0)
    net = HopfieldClassical(P)
    s, conv, _, E = net.run(random_patterns(1, 50, rng=1)[0], rng=2, record_energy=True)
    assert conv and np.all(np.diff(E) <= 1e-12) and net.is_stable(s)


def test_energy_never_increases_dense():
    P = random_patterns(30, 50, rng=3)
    for kind in ("poly", "rectified"):
        for n in (2, 3, 4):
            net = DenseAssociativeMemory(P, n=n, kind=kind)
            s, conv, _, E = net.run(random_patterns(1, 50, rng=4)[0], rng=5, record_energy=True)
            assert conv and np.all(np.diff(E) <= 1e-12)


def test_graded_energy_is_lyapunov():
    P = random_patterns(4, 40, rng=6)
    net = HopfieldGraded(HopfieldClassical(P).T, gain=5.0)
    _, _, conv, E = net.run(random_patterns(1, 40, rng=7)[0], dt=0.02, max_steps=20000,
                            record_energy=True)
    assert conv and np.all(np.diff(E) <= 1e-9)


def test_all_models_recall_a_light_load():
    P = random_patterns(4, 100, rng=8)
    x = flip_pixels(P[0], 0.1, rng=9)
    for spec in ({"model": "1982"}, {"model": "1984", "gain": 20.0},
                 {"model": "2016", "n": 3}):
        s = make_retriever(spec, P)(x, 10)
        assert overlap(s, P[0]) == 1.0


def test_dense_exceeds_classical_capacity():
    """N=60, P=40: far above 0.14 N. Classical fails, dense n=4 recalls."""
    P = random_patterns(40, 60, rng=11)
    x = flip_pixels(P[0], 0.05, rng=12)
    cl = overlap(make_retriever({"model": "1982"}, P)(x, 1), P[0])
    de = overlap(make_retriever({"model": "2016", "n": 4}, P)(x, 1), P[0])
    assert cl < 0.99 and de == 1.0
