"""Dense associative memory (Krotov and Hopfield, 2016), pattern-storage form.

    E(s) = - sum_mu F(xi^mu . s),   F(x) = x^n  ('poly')  or  max(x, 0)^n  ('rectified')
    update: s_i <- sign( sum_mu [ F(xi_i^mu + sum_{j != i} xi_j^mu s_j)
                                  - F(-xi_i^mu + sum_{j != i} xi_j^mu s_j) ] )
The update picks the sign of s_i that gives the lower energy, so E never increases for any F.
For n = 2 and 'poly' the rule has the same sign as the 1982 Hebbian rule (tested), so n = 2
is the classical Hopfield network and n > 2 is the dense (modern) generalization.
x is divided by N inside F; this is a positive rescaling and does not change any sign.
These equations are written from the published description; check them against the paper.
"""
import numpy as np


class DenseAssociativeMemory:
    def __init__(self, patterns, n=3, kind="poly"):
        self.Xi = np.asarray(patterns, float)            # (P, N)
        self.XiT = np.ascontiguousarray(self.Xi.T)       # (N, P), fast column access
        self.P, self.N = self.Xi.shape
        self.n = int(n)
        self.kind = kind

    def F(self, x):
        z = x / self.N
        if self.kind == "rectified":
            z = np.maximum(z, 0.0)
        return z ** self.n

    def energy(self, s):
        return float(-np.sum(self.F(self.Xi @ s)))

    def field(self, s):
        """Vector of sum_mu [F(s_mu + xi_i) - F(s_mu - xi_i)] for every neuron i."""
        m = self.Xi @ s
        S = m[:, None] - self.Xi * s[None, :]
        return (self.F(S + self.Xi) - self.F(S - self.Xi)).sum(axis=0)

    def is_stable(self, s):
        h = self.field(s)
        return bool(np.all(h * s >= 0))

    def run(self, s0, max_sweeps=100, rng=None, record_energy=False):
        """Asynchronous random-order updates. Returns (state, converged, sweeps, energies)."""
        rng = np.random.default_rng(rng)
        s = np.array(s0, float)
        energies = [self.energy(s)] if record_energy else []
        for sweep in range(1, max_sweeps + 1):
            m = self.Xi @ s
            changed = False
            for i in rng.permutation(self.N):
                col = self.XiT[i]
                S = m - col * s[i]
                f = float(np.sum(self.F(S + col) - self.F(S - col)))
                if f > 0:
                    new = 1.0
                elif f < 0:
                    new = -1.0
                else:
                    continue
                if new != s[i]:
                    m += col * (new - s[i])
                    s[i] = new
                    changed = True
                    if record_energy:
                        energies.append(self.energy(s))
            if not changed:
                return s, True, sweep, energies
        return s, False, max_sweeps, energies
