import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402
from hfcompare import make_retriever, random_patterns, flip_pixels, overlap  # noqa: E402

# the model specifications compared in the synthetic experiments
SPECS = [
    {"model": "1982"},
    {"model": "1984", "gain": 20.0},
    {"model": "2016", "n": 2},
    {"model": "2016", "n": 3},
    {"model": "2016", "n": 4},
    {"model": "2016", "n": 6},
]


def recall_rate(spec, N, P, trials, flip, p_plus=0.5, rng=None, thresh=0.99):
    """Fraction of trials in which a cue (a stored pattern with `flip` of its entries flipped)
    is driven back to the stored pattern (overlap >= thresh). New random patterns each trial."""
    rng = np.random.default_rng(rng)
    ok = 0
    for _ in range(trials):
        pats = random_patterns(P, N, p_plus, rng)
        k = int(rng.integers(P))
        s = make_retriever(spec, pats)(flip_pixels(pats[k], flip, rng), rng)
        ok += int(overlap(s, pats[k]) >= thresh)
    return ok / trials


def binom_se(p, n):
    return float(np.sqrt(max(p * (1 - p), 1e-12) / n))
