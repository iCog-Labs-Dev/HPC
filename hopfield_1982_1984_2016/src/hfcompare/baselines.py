"""Simple reference classifiers for context."""
import numpy as np

from .optim import Adam


def nearest_centroid_predict(Xtr, ytr, Xte):
    cents = np.array([Xtr[ytr == c].mean(axis=0) for c in range(int(ytr.max()) + 1)])
    d = (Xte ** 2).sum(1)[:, None] - 2 * Xte @ cents.T + (cents ** 2).sum(1)[None, :]
    return np.argmin(d, axis=1)


def softmax_regression_fit_predict(Xtr, ytr, Xte, epochs=20, batch=256, lr=0.01, rng=0):
    rng = np.random.default_rng(rng)
    C = int(ytr.max()) + 1
    p = {"W": np.zeros((Xtr.shape[1], C)), "b": np.zeros(C)}
    opt = Adam(p, lr=lr)
    Y = np.eye(C)[ytr]
    for _ in range(epochs):
        order = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), batch):
            idx = order[i:i + batch]
            z = Xtr[idx] @ p["W"] + p["b"]
            z -= z.max(1, keepdims=True)
            pr = np.exp(z)
            pr /= pr.sum(1, keepdims=True)
            g = (pr - Y[idx]) / len(idx)
            opt.step({"W": Xtr[idx].T @ g, "b": g.sum(0)})
    return np.argmax(Xte @ p["W"] + p["b"], axis=1)
