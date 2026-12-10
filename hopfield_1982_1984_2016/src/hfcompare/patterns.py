"""Pattern generation and corruption helpers. All patterns are +/-1 vectors."""
import numpy as np


def random_patterns(num, n, p_plus=0.5, rng=None):
    """num random +/-1 patterns of length n; each entry is +1 with probability p_plus.

    p_plus = 0.5 gives uncorrelated patterns. p_plus far from 0.5 gives patterns with a
    common bias and therefore a positive mean pairwise overlap (correlated patterns).
    """
    rng = np.random.default_rng(rng)
    return np.where(rng.random((num, n)) < p_plus, 1.0, -1.0)


def mean_pairwise_overlap(patterns):
    """Mean of (1/N) xi^mu . xi^nu over pairs mu != nu."""
    P = np.asarray(patterns, float)
    C = P @ P.T / P.shape[1]
    return float(C[~np.eye(len(P), dtype=bool)].mean())


def flip_pixels(x, fraction, rng=None):
    """Flip a fraction of the entries of a +/-1 vector."""
    rng = np.random.default_rng(rng)
    out = np.array(x, float)
    k = int(round(fraction * out.size))
    if k:
        out[rng.choice(out.size, size=k, replace=False)] *= -1
    return out


def erase_bottom(x, side, fraction=0.5):
    """Set the bottom `fraction` of rows of a side x side image to -1."""
    img = np.array(x, float).reshape(side, side)
    img[int(round(side * (1 - fraction))):, :] = -1.0
    return img.reshape(-1)


def overlap(a, b):
    """(1/N) sign(a).sign(b); 1 means identical sign patterns."""
    a = np.where(np.asarray(a) >= 0, 1.0, -1.0)
    b = np.where(np.asarray(b) >= 0, 1.0, -1.0)
    return float(a @ b / a.size)
