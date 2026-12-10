"""Experiment 3 (synthetic): exact relations between the three models.

(a) 2016 with n = 2 is the 1982 rule: the dense field equals (4/N) times the Hebbian field.
(b) The dense energy for n = 2 equals (2 N E_1982 - P N) / N^2.
(c) Energy never increases along runs of the 1982, 1984 and 2016 dynamics (Lyapunov check).
(d) 1984 vs 1982: fraction of strictly stable 1982 fixed points that remain minima of the
    graded model, as the gain grows (paper: 1:1 correspondence in the high-gain limit).
"""
import numpy as np

import common  # noqa: F401
from hfcompare import (HopfieldClassical, HopfieldGraded, DenseAssociativeMemory,
                       random_patterns)

rng = np.random.default_rng(0)
N, P = 60, 5
pats = random_patterns(P, N, rng=1)
cl, de2 = HopfieldClassical(pats), DenseAssociativeMemory(pats, n=2)
states = [rng.choice([-1.0, 1.0], size=N) for _ in range(200)]
err_a = max(np.max(np.abs(de2.field(s) - 4.0 / N * cl.field(s))) for s in states)
err_b = max(abs(de2.energy(s) - (2 * N * cl.energy(s) - P * N) / N ** 2) for s in states)
print("(a) max |dense_field(n=2) - (4/N) * hebbian_field| over 200 random states: %.2e" % err_a)
print("(b) max |E_dense(n=2) - (2 N E_1982 - P N)/N^2| over 200 random states:     %.2e" % err_b)

print("\n(c) largest energy increase along a run (should be <= 0 up to rounding), 20 runs each:")
worst = {"1982": 0.0, "1984 (gain 5)": 0.0, "2016 n=3": 0.0, "2016 n=3 rectified": 0.0}
for t in range(20):
    s0 = rng.choice([-1.0, 1.0], size=N)
    E = cl.run(s0, rng=t, record_energy=True)[3]
    worst["1982"] = max(worst["1982"], float(np.max(np.diff(E))) if len(E) > 1 else 0.0)
    E = HopfieldGraded(cl.T, gain=5.0).run(s0, dt=0.02, max_steps=20000, record_energy=True)[3]
    worst["1984 (gain 5)"] = max(worst["1984 (gain 5)"], float(np.max(np.diff(E))))
    for key, kind in (("2016 n=3", "poly"), ("2016 n=3 rectified", "rectified")):
        E = DenseAssociativeMemory(pats, n=3, kind=kind).run(s0, rng=t, record_energy=True)[3]
        worst[key] = max(worst[key], float(np.max(np.diff(E))) if len(E) > 1 else 0.0)
for k, v in worst.items():
    print(f"    {k:<20} {v:+.2e}")

print("\n(d) strictly stable 1982 fixed points retained as minima of the 1984 model (N=60, P=4):")
pats = random_patterns(4, 60, rng=2)
cl = HopfieldClassical(pats)
fixed = {}
for t in range(1500):
    s = cl.run(rng.choice([-1.0, 1.0], size=60), rng=t)[0]
    fixed[tuple(s.astype(int))] = s
strict = [s for s in fixed.values() if np.min(np.abs(cl.field(s))) > 1e-9]
print(f"    {len(fixed)} fixed points found, {len(strict)} strictly stable (all local fields nonzero)")
print("    gain   retained")
for g in (0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
    net = HopfieldGraded(cl.T, gain=g)
    kept = 0
    for s in strict:
        sg, V, conv, _ = net.run(s, dt=0.02, max_steps=40000, tol=1e-8)
        kept += int(np.array_equal(sg, s) and np.max(np.abs(V)) > 1e-3)
    print(f"    {g:>5.1f}  {kept:>3d}/{len(strict)}")
