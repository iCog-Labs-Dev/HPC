"""Experiment 5 (images): associative memory on digit images.

Question: used as content-addressable memories of real images, how do 1982, 1984 and 2016
compare, and does the dense network cope with the correlation of real data?
Setup: binarize images (+1 above 127, else -1; N = pixels). Store m training images
(m/10 per class). A test image is the cue; the network runs to an attractor; the predicted
label is the label of the stored image with the highest overlap with the final state.
'nearest stored (no dynamics)' applies the same rule to the raw cue, so it measures how
much the dynamics add or remove. Conditions: clean, 10% / 20% flipped pixels, bottom half erased.
Accuracy is shown with its binomial standard error.
Hypothesis: the dense energy F(x) = x^n sharpens toward winner-take-all as n grows, so with
large n the dense network should approach the 'nearest stored' reference, while low n
(1982 is n = 2) is pulled to spurious common states by the correlation of real images.
"""
import argparse

import numpy as np

import common  # noqa: F401
from common import binom_se
from hfcompare import make_retriever, spec_label, flip_pixels, erase_bottom
from hfcompare.data import load_dataset, binarize

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="digits", choices=["digits", "mnist"])
ap.add_argument("--mnist-path", default=None)
ap.add_argument("--m", default="10,50,200")
ap.add_argument("--n-test", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

d = load_dataset(args.dataset, args.mnist_path)
Btr, Bte = binarize(d["x_train"]), binarize(d["x_test"])
ytr, yte, side = d["y_train"], d["y_test"], d["side"]
rng = np.random.default_rng(args.seed)
tid = rng.choice(len(Bte), size=min(args.n_test, len(Bte)), replace=False)
Bte, yte = Bte[tid], yte[tid]
specs = [{"model": "1982"}, {"model": "1982", "center": True},
         {"model": "1984", "gain": 10.0}, {"model": "1984", "gain": 10.0, "center": True},
         {"model": "2016", "n": 2}, {"model": "2016", "n": 4}, {"model": "2016", "n": 8},
         {"model": "2016", "n": 16}, {"model": "2016", "n": 32}]
conds = {"clean": lambda x: x,
         "flip10": lambda x: flip_pixels(x, 0.10, rng),
         "flip20": lambda x: flip_pixels(x, 0.20, rng),
         "erase_bottom_half": lambda x: erase_bottom(x, side, 0.5)}
print(f"dataset={args.dataset} (N={Btr.shape[1]}), {len(Bte)} test images, seed={args.seed}")
for m in [int(v) for v in args.m.split(",")]:
    per = max(m // 10, 1)
    ids = np.concatenate([rng.choice(np.where(ytr == c)[0], size=per, replace=False) for c in range(10)])
    S, sy = Btr[ids], ytr[ids]
    retr = {spec_label(s): make_retriever(s, S) for s in specs}
    print(f"\n== m = {len(ids)} stored images ({per} per class); accuracy +/- s.e. ==")
    print(f"{'model':<20}" + "".join(f"{c:>20}" for c in conds), flush=True)
    base = []
    for cname, f in conds.items():
        X = np.array([f(x) for x in Bte])
        base.append(np.mean(sy[np.argmax(X @ S.T, axis=1)] == yte))
    print(f"{'nearest stored (no dynamics)':<20}" + "".join(f"{b:>13.3f} +/-{binom_se(b, len(yte)):.3f}" for b in base))
    for name, fn in retr.items():
        row = []
        for cname, f in conds.items():
            ok = 0
            for x, y in zip(Bte, yte):
                s = fn(f(x), rng)
                ok += int(sy[np.argmax(S @ s)] == y)
            a = ok / len(yte)
            row.append(f"{a:>13.3f} +/-{binom_se(a, len(yte)):.3f}")
        print(f"{name:<20}" + "".join(row), flush=True)
