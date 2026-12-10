"""Experiment 2 (synthetic): robustness to cue noise at fixed memory load.

Question: how much corruption of the cue can each network repair?
Setup: N neurons, P random patterns, cue = a stored pattern with a fraction of entries
flipped; success = overlap >= 0.99 with the stored pattern. Two loads are shown: a light
load inside the classical capacity and a heavy load above it.
"""
import argparse

from common import SPECS, recall_rate
from hfcompare import spec_label

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=100)
ap.add_argument("--trials", type=int, default=40)
ap.add_argument("--loads", default="10,40")
ap.add_argument("--flips", default="0.0,0.05,0.10,0.20,0.30,0.40")
args = ap.parse_args()
flips = [float(f) for f in args.flips.split(",")]
labels = [spec_label(s) for s in SPECS]
for P in [int(p) for p in args.loads.split(",")]:
    print(f"\nN={args.N}, P={P} (P/N={P / args.N:.2f}), {args.trials} trials per cell; entries = recall success rate")
    print(f"{'flip':>5}  " + "  ".join(f"{l:>14}" for l in labels), flush=True)
    for f in flips:
        row = [f"{recall_rate(s, args.N, P, args.trials, f, rng=2000 + int(f * 100) + P):>14.2f}" for s in SPECS]
        print(f"{f:>5.2f}  " + "  ".join(row), flush=True)
