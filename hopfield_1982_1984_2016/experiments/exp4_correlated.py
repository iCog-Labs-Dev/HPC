"""Experiment 4 (synthetic): correlated patterns.

Question: does the memory limit of the 1982 rule depend on correlation between patterns,
and does the 2016 dense network tolerate it? (Images such as MNIST are strongly correlated:
in our earlier MNIST test the digit prototypes overlapped 0.74 on average.)
Setup: each pattern entry is +1 with probability p_plus. p_plus = 0.5 is uncorrelated; the
further p_plus is from 0.5, the larger the mean pairwise overlap. N neurons, P patterns,
cue = stored pattern with 10% flipped, success = overlap >= 0.99.
"""
import argparse

import numpy as np

from common import recall_rate
from hfcompare import random_patterns, mean_pairwise_overlap

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=100)
ap.add_argument("--trials", type=int, default=40)
ap.add_argument("--loads", default="5,10,30")
args = ap.parse_args()
specs = [{"model": "1982"}, {"model": "1982", "center": True}, {"model": "1984", "gain": 20.0},
         {"model": "2016", "n": 3}, {"model": "2016", "n": 6}]
names = ["1982", "1982+centered", "1984(g=20)", "2016(n=3)", "2016(n=6)"]
for P in [int(p) for p in args.loads.split(",")]:
    print(f"\nN={args.N}, P={P}, cue flip 0.10, {args.trials} trials per cell; entries = recall success rate")
    print(f"{'p_plus':>6} {'mean_overlap':>13}  " + "  ".join(f"{n:>14}" for n in names), flush=True)
    for pp in (0.5, 0.4, 0.3, 0.2, 0.1):
        mo = np.mean([mean_pairwise_overlap(random_patterns(P, args.N, pp, rng=r)) for r in range(10)])
        row = [f"{recall_rate(s, args.N, P, args.trials, 0.10, p_plus=pp, rng=3000 + P + int(pp * 10)):>14.2f}"
               for s in specs]
        print(f"{pp:>6.2f} {mo:>13.3f}  " + "  ".join(row), flush=True)
