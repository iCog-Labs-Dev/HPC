"""Experiment 1 (synthetic): storage capacity of 1982, 1984 and 2016 networks.

Question: how many random +/-1 patterns can each network store and recall?
Setup: N neurons, P uncorrelated random patterns, cue = a stored pattern with 10% of its
entries flipped, success = final overlap >= 0.99 with the stored pattern. The table gives
the success rate over independent trials (binomial standard error <= 0.5/sqrt(trials)).
Hypotheses: 1982 and 1984 fail beyond about 0.14 N patterns; the 2016 dense network with
interaction order n stores many more (growth with N^(n-1) is the published claim);
n = 2 behaves like 1982.
"""
import argparse

import common
from common import SPECS, recall_rate
from hfcompare import spec_label

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=100)
ap.add_argument("--trials", type=int, default=40)
ap.add_argument("--flip", type=float, default=0.10)
ap.add_argument("--grid", default="5,10,15,20,30,50,100,200,400")
args = ap.parse_args()
grid = [int(g) for g in args.grid.split(",")]
labels = [spec_label(s) for s in SPECS]
print(f"N={args.N}, cue flip fraction {args.flip}, {args.trials} trials per cell; entries = recall success rate")
print(f"{'P':>5} {'P/N':>6}  " + "  ".join(f"{l:>14}" for l in labels), flush=True)
rates = {l: [] for l in labels}
for P in grid:
    row = []
    for spec, l in zip(SPECS, labels):
        r = recall_rate(spec, args.N, P, args.trials, args.flip, rng=1000 + P)
        rates[l].append(r)
        row.append(f"{r:>14.2f}")
    print(f"{P:>5d} {P / args.N:>6.2f}  " + "  ".join(row), flush=True)
print("\ncapacity P* = largest P in the grid with success rate >= 0.90 (all smaller P also >= 0.90):")
for l in labels:
    best = 0
    for P, r in zip(grid, rates[l]):
        if r >= 0.9:
            best = P
        else:
            break
    print(f"  {l:<16} P* = {best:>4d}  (P*/N = {best / args.N:.2f})")
