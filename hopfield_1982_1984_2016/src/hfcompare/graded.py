"""Hopfield (1984): graded-response neurons, continuous deterministic dynamics.

    C du_i/dt = sum_j T_ij V_j - u_i/R + I_i,   V_i = g(gain * u_i),   g = tanh   (Eq. 5)
    E(V) = -1/2 V.T.V + (1/gain) sum_i (1/R) int_0^{V_i} g^-1(x) dx - I.V
(the printed Eq. 7 of the paper has +I.V; Eq. 8 requires -I.V). C = R = 1 here, I = 0.
"""
import numpy as np


def _int_ginv_from_arg(x):
    """int_0^{tanh x} atanh(v) dv = x tanh x - ln cosh x, stable for large |x|."""
    ax = np.abs(x)
    logcosh = ax + np.log1p(np.exp(-2.0 * ax)) - np.log(2.0)
    return np.tanh(x) * x - logcosh


class HopfieldGraded:
    def __init__(self, T, gain=10.0):
        self.T = np.asarray(T, float)
        self.gain = float(gain)
        self.n_neurons = self.T.shape[0]

    def output(self, u):
        return np.tanh(self.gain * u)

    def du_dt(self, u):
        return self.T @ self.output(u) - u

    def step(self, u, dt):
        k1 = self.du_dt(u)
        k2 = self.du_dt(u + 0.5 * dt * k1)
        k3 = self.du_dt(u + 0.5 * dt * k2)
        k4 = self.du_dt(u + dt * k3)
        return u + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    def energy_from_u(self, u):
        V = self.output(u)
        return float(-0.5 * V @ self.T @ V + np.sum(_int_ginv_from_arg(self.gain * u)) / self.gain)

    def run(self, s0, dt=0.1, max_steps=3000, tol=1e-5, start_scale=0.9, record_energy=False):
        """Integrate Eq. 5 from V = start_scale * s0 until max |du/dt| < tol.

        Returns (sign_state, V, converged, energies).
        """
        V0 = np.clip(start_scale * np.asarray(s0, float), -0.999999, 0.999999)
        u = np.arctanh(V0) / self.gain
        energies = [self.energy_from_u(u)] if record_energy else []
        converged = False
        for _ in range(max_steps):
            if np.max(np.abs(self.du_dt(u))) < tol:
                converged = True
                break
            u = self.step(u, dt)
            if record_energy:
                energies.append(self.energy_from_u(u))
        V = self.output(u)
        return np.where(V >= 0, 1.0, -1.0), V, converged, energies
