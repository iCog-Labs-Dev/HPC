"""Trainable dense associative memory classifier (Krotov and Hopfield, 2016).

K memory units each hold a vector (Wv[mu] over the D visible pixels, Wl[mu] over the C label
neurons). With the pixels clamped to the image v and all label neurons at -1, the response
of label neuron alpha is the energy drop when it switches to +1:

    B_mu      = Wv[mu] . v - sum_gamma Wl[mu, gamma]          (all labels at -1)
    A_mu,alpha = B_mu + 2 Wl[mu, alpha]                       (label alpha at +1)
    logit_alpha = sum_mu [ F(A_mu,alpha) - F(B_mu) ],   F(x) = max(x, 0)^n
    p = softmax(beta * logit),  loss = cross-entropy

The weights are trained by gradient descent (Adam); gradients are written by hand and
checked against finite differences in the tests. n is the interaction order: larger n
means a more strongly nonlinear energy. Written from the published description; check
against the paper.
"""
import numpy as np

from .optim import Adam


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class DenseAMClassifier:
    def __init__(self, n_features, n_classes, K=100, n=3, beta=1.0, init_std=None,
                 label_std=0.1, rng=0):
        rng = np.random.default_rng(rng)
        std = init_std if init_std is not None else 1.0 / np.sqrt(n_features)
        self.n, self.beta, self.K, self.C = int(n), float(beta), K, n_classes
        self.p = {"Wv": rng.normal(0.0, std, (K, n_features)),
                  "Wl": rng.normal(0.0, label_std, (K, n_classes))}

    def _F(self, x):
        return np.maximum(x, 0.0) ** self.n

    def _dF(self, x):
        return np.where(x > 0, self.n * np.maximum(x, 0.0) ** (self.n - 1), 0.0)

    def forward(self, X):
        Wv, Wl = self.p["Wv"], self.p["Wl"]
        B = X @ Wv.T - Wl.sum(axis=1)[None, :]            # (b, K)
        A = B[:, :, None] + 2.0 * Wl[None, :, :]          # (b, K, C)
        logits = (self._F(A) - self._F(B)[:, :, None]).sum(axis=1)
        return B, A, logits

    def logits(self, X):
        return self.forward(X)[2]

    def predict(self, X, batch=1000):
        return np.concatenate([np.argmax(self.logits(X[i:i + batch]), axis=1)
                               for i in range(0, len(X), batch)])

    def loss_and_grads(self, X, Y):
        b = len(X)
        B, A, z = self.forward(X)
        p = _softmax(self.beta * z)
        loss = float(-np.mean(np.sum(Y * np.log(p + 1e-12), axis=1)))
        dz = self.beta * (p - Y) / b                       # (b, C)
        dA = self._dF(A)                                   # (b, K, C)
        dB = np.einsum("bc,bkc->bk", dz, dA) - self._dF(B) * dz.sum(axis=1)[:, None]
        dWl = 2.0 * np.einsum("bc,bkc->kc", dz, dA) - dB.sum(axis=0)[:, None]
        dWv = dB.T @ X
        return loss, {"Wv": dWv, "Wl": dWl}

    def fit(self, X, y, epochs=10, batch=128, lr=1e-3, rng=0, X_val=None, y_val=None,
            verbose=True):
        rng = np.random.default_rng(rng)
        Y = np.eye(self.C)[y]
        opt = Adam(self.p, lr=lr)
        history = []
        for ep in range(1, epochs + 1):
            order = rng.permutation(len(X))
            losses = []
            for i in range(0, len(X), batch):
                idx = order[i:i + batch]
                loss, g = self.loss_and_grads(X[idx], Y[idx])
                if not np.isfinite(loss):
                    raise FloatingPointError("training diverged; lower lr or beta, or n")
                opt.step(g)
                losses.append(loss)
            tr = float(np.mean(self.predict(X) == y))
            va = float(np.mean(self.predict(X_val) == y_val)) if X_val is not None else float("nan")
            history.append((ep, float(np.mean(losses)), tr, va))
            if verbose:
                print(f"    epoch {ep:>3d}  loss {history[-1][1]:.4f}  train_acc {tr:.4f}  val_acc {va:.4f}",
                      flush=True)
        return history
