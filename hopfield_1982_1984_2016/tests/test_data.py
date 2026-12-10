import numpy as np
from hfcompare.data import binarize, to_bipolar_gray, load_digits_dataset
from hfcompare.patterns import random_patterns, mean_pairwise_overlap, erase_bottom, flip_pixels


def test_binarize_and_gray():
    x = np.array([0, 127, 128, 255])
    assert np.array_equal(binarize(x), [-1, -1, 1, 1])
    assert np.allclose(to_bipolar_gray(x), [-1, 2 * 127 / 255 - 1, 2 * 128 / 255 - 1, 1])


def test_digits_split():
    xtr, ytr, xte, yte = load_digits_dataset()
    assert xtr.shape[1] == 64 and len(xtr) + len(xte) == 1797 and set(ytr) == set(range(10))


def test_patterns_bias_gives_correlation():
    assert abs(mean_pairwise_overlap(random_patterns(50, 400, 0.5, rng=0))) < 0.05
    assert mean_pairwise_overlap(random_patterns(50, 400, 0.2, rng=0)) > 0.3


def test_corruptions():
    x = np.ones(64)
    assert np.sum(flip_pixels(x, 0.25, rng=0) != x) == 16
    assert np.all(erase_bottom(x, 8).reshape(8, 8)[4:] == -1)
