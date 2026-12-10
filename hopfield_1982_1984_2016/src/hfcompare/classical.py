"""Hopfield (1982): two-state neurons, Hebbian outer-product storage, asynchronous updates.

    T_ij = (1/N) sum_mu xi_i^mu xi_j^mu   (i != j),   T_ii = 0
    E(s) = -1/2 sum_{i != j} T_ij s_i s_j
    update: s_i <- +1 if sum_j T_ij s_j > 0, -1 if < 0, unchanged if = 0

center=True subtracts the per-neuron mean over the stored patterns first (covariance
rule); it is an extension used for correlated patterns, not part of the 1982 paper.
"""
import numpy as np


class HopfieldClassical:
    def __init__(self, patterns, center=False):
        X = np.asarray(patterns, float)
        self.n_neurons = X.shape[1]
        if center:
            X = X - X.mean(axis=0, keepdims=True)
        T = X.T @ X / self.n_neurons
        np.fill_diagonal(T, 0.0)
        self.T = T

    def energy(self, s):
        return float(-0.5 * s @ self.T @ s)

    def field(self, s):
        return self.T @ s

    def is_stable(self, s):
        """True if no neuron wants to change (a zero field is neutral)."""
        h = self.T @ s
        return bool(np.all(h * s >= 0))

    def run(self, s0, max_sweeps=100, rng=None, record_energy=False):
        """Asynchronous random-order updates until a full sweep changes nothing.

        Returns (state, converged, sweeps, energies).
        """
        rng = np.random.default_rng(rng)
        s = np.array(s0, float)
        energies = [self.energy(s)] if record_energy else []
        for sweep in range(1, max_sweeps + 1):
            h = self.T @ s
            changed = False
            for i in rng.permutation(self.n_neurons):
                if h[i] > 0:
                    new = 1.0
                elif h[i] < 0:
                    new = -1.0
                else:
                    continue
                if new != s[i]:
                    h += self.T[:, i] * (new - s[i])
                    s[i] = new
                    changed = True
                    if record_energy:
                        energies.append(self.energy(s))
            if not changed:
                return s, True, sweep, energies
        return s, False, max_sweeps, energies
