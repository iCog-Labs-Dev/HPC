import numpy as np
from hfcompare import DenseAMClassifier


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 8))
    y = rng.integers(0, 3, 6)
    Y = np.eye(3)[y]
    for n in (2, 3):
        clf = DenseAMClassifier(8, 3, K=5, n=n, beta=0.7, init_std=0.5, label_std=0.5, rng=1)
        _, g = clf.loss_and_grads(X, Y)
        for name in ("Wv", "Wl"):
            W = clf.p[name]
            for _ in range(6):
                idx = tuple(rng.integers(0, s) for s in W.shape)
                old = W[idx]
                h = 1e-6
                W[idx] = old + h
                lp = clf.loss_and_grads(X, Y)[0]
                W[idx] = old - h
                lm = clf.loss_and_grads(X, Y)[0]
                W[idx] = old
                assert abs((lp - lm) / (2 * h) - g[name][idx]) < 1e-5


def test_training_learns_a_simple_problem():
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(3, 10)) * 1.5
    y = rng.integers(0, 3, 300)
    X = centers[y] + 0.3 * rng.normal(size=(300, 10))
    clf = DenseAMClassifier(10, 3, K=20, n=2, beta=1.0, rng=2)
    clf.fit(X, y, epochs=30, batch=32, lr=5e-3, verbose=False)
    assert np.mean(clf.predict(X) == y) > 0.9
