"""Unit and property tests for Hopfield (1984) continuous graded-response model."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

from hopfield_jax.core.dynamics import lyapunov_monotone, run_to_equilibrium
from hopfield_jax.core.patterns import flip_fraction, random_patterns
from hopfield_jax.core.stats import fit_power_law
from hopfield_jax.core.utils import make_key
from hopfield_jax.models.hopfield_1982 import Hopfield1982
from hopfield_jax.models.hopfield_1984 import (
    Hopfield1984,
    displacement_law,
    stable_state_correspondence,
)
from hopfield_jax.models.hopfield_1984_extras import (
    energy_along_trajectory,
    hopf_threshold,
    perturb_asymmetric,
    simulate_ring,
    spiking_sde,
    two_neuron_equilibria,
)


@pytest.mark.parametrize("gain", ["atan", "tanh"])
def test_gain_integral_and_energy_identities(gain: str):
    pats = random_patterns(make_key(0), K=3, N=12)
    m = Hopfield1984.fit(pats, {"model": {"name": "hopfield_1984", "gain": gain, "lam": 3.5}})

    # g range, g'(0) = 1, g_inv(g(x)) = x
    xs = jnp.linspace(-2.0, 2.0, 21)
    vs = m.g(xs)
    assert jnp.all((vs > -1.0) & (vs < 1.0))
    assert abs(float(jax.grad(m.g)(0.0)) - 1.0) < 1e-10
    assert jnp.allclose(m.g_inv(vs), xs, atol=1e-10)

    # integral_term vs scipy.integrate.quad to 1e-8
    v_test = 0.65
    quad_val, _ = integrate.quad(lambda v: float(m.g_inv(jnp.asarray(v)) / m.lam), 0.0, v_test)
    assert abs(float(m.integral_term(jnp.asarray(v_test))) - quad_val) < 1e-8
    assert abs(float(jax.grad(m.integral_term)(v_test)) - float(m.g_inv(jnp.asarray(v_test)) / m.lam)) < 1e-10

    # Energy-gradient identity: -dE/dV = T V + I - g_inv(V)/(lam R)
    V = jax.random.uniform(make_key(1), (12,), minval=-0.8, maxval=0.8)
    neg_grad = -jax.grad(m.energy)(V)
    expected = m.T @ V + m.I - m.g_inv(V) / (m.lam * m.R)
    assert jnp.allclose(neg_grad, expected, atol=1e-9)

    # Eq. 8-10: analytic dE/dt matches autodiff and is <= 0
    u = jax.random.normal(make_key(2), (12,))
    du = m.rhs(u)
    dV = jax.jvp(m.output, (u,), (du,))[1]
    dE_autodiff = float(jnp.dot(jax.grad(m.energy)(m.output(u)), dV))
    dE_analytic = float(-jnp.sum(m.C * dV * du))
    assert abs(dE_autodiff - dE_analytic) < 1e-8
    assert dE_analytic <= 1e-12


def test_jacobian_critical_gain_and_asymmetric_control():
    pats = random_patterns(make_key(3), K=2, N=10)
    m = Hopfield1984.fit(pats, {"model": {"name": "hopfield_1984", "lam": 2.0}})
    u = jax.random.normal(make_key(4), (10,))
    assert jnp.allclose(m.jacobian(u), jax.jacfwd(m.rhs)(u), atol=1e-9)

    lam_c = float(m.lam_critical())
    m_below = replace(m, lam=jnp.asarray(0.8 * lam_c))
    m_above = replace(m, lam=jnp.asarray(1.2 * lam_c))
    eig_below = np.max(np.real(np.linalg.eigvals(np.array(m_below.jacobian(jnp.zeros(10))))))
    eig_above = np.max(np.real(np.linalg.eigvals(np.array(m_above.jacobian(jnp.zeros(10))))))
    assert eig_below < 0.0 and eig_above > 0.0

    # Negative control: strong asymmetry can violate Lyapunov monotonicity
    m_asym = replace(m, T=perturb_asymmetric(m.T, 2.0, make_key(5)), lam=jnp.asarray(5.0))
    _, _, _, traj = run_to_equilibrium(m_asym.rhs, u, dt=0.05, t_max=10.0, tol=1e-6, integrator="rk4", record=True)
    assert not bool(lyapunov_monotone(energy_along_trajectory(m_asym, traj), tol=1e-10))


def test_fig3_correspondence_displacement_and_ring():
    roots = two_neuron_equilibria(lam=1.4)
    stable = [r for r in roots if r["stable"]]
    assert len(stable) == 2
    for r in stable:
        assert abs(abs(r["V"][0]) - 0.5729) < 1e-3
        assert abs(r["E"] - (-0.0530)) < 1e-3

    # Stable-state correspondence on N=8
    pats = random_patterns(make_key(6), K=2, N=8)
    m84 = Hopfield1984.fit(pats, {"model": {"name": "hopfield_1984", "lam": 20.0}})
    m82 = Hopfield1982.fit(pats, {"model": {"name": "hopfield_1982", "weight_norm": "N"}})
    corners, st84 = stable_state_correspondence(m84.T)
    st82 = jax.vmap(m82.is_fixed_point)(corners)
    assert jnp.array_equal(st84, st82)

    # Recall and vmap over lam
    cue = flip_fraction(make_key(7), pats[0], 0.1)
    lams = jnp.array([10.0, 20.0, 40.0])
    res_lams = jax.vmap(lambda l: replace(m84, lam=l).recall(cue, make_key(8)).state[0])(lams)
    assert res_lams.shape == (3, 8)

    # Displacement law slope ~ -1
    lams_disp = np.array([10.0, 20.0, 40.0, 80.0])
    disps = [float(displacement_law(l, 1.0)) for l in lams_disp]
    _, slope, _, _ = fit_power_law(lams_disp, disps)
    assert abs(slope - (-1.0)) < 0.05

    # Ring oscillator Hopf bifurcation at k*lam = 2
    lam_h = hopf_threshold(1.0)
    assert abs(lam_h - 2.0) < 1e-12
    _, osc_below = simulate_ring(1.0, 1.6, t_max=40.0)
    _, osc_above = simulate_ring(1.0, 2.6, t_max=40.0)
    assert (not osc_below) and osc_above


@pytest.mark.slow
def test_spiking_sde_limit_slow():
    pats = random_patterns(make_key(9), K=1, N=8)
    m = Hopfield1984.fit(pats, {"model": {"name": "hopfield_1984", "lam": 5.0}})
    _, mean_g = spiking_sde(m.T, 5.0, V0=0.01, F_rate=100.0, C=1.0, R=1.0, key=make_key(10), t_max=10.0, dt=0.02)
    assert jnp.all(jnp.isfinite(mean_g))