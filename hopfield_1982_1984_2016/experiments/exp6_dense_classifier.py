"""Experiment 6 (images): the 2016 trainable dense associative memory as a classifier.

Question: with learned memory vectors, how does accuracy depend on the interaction order n?
Setup: pixels scaled to [-1, 1]; K memory units; label neurons clamped to -1; the label
response is the energy drop when it switches to +1; softmax cross-entropy, Adam. n = 1 is a
rectified-linear model; n = 2 is the lowest order that is a (rectified) quadratic energy.
References: nearest centroid (no training) and softmax regression (linear).
Note: this is the learned classifier of the 2016 paper, not the pattern-storage memory of
experiment 5; the two share the energy F(xi . sigma).
"""
import argparse

import numpy as np

import common  # noqa: F401
from hfcompare import DenseAMClassifier
from hfcompare.baselines import nearest_centroid_predict, softmax_regression_fit_predict
from hfcompare.data import load_dataset, to_bipolar_gray

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="digits", choices=["digits", "mnist"])
ap.add_argument("--mnist-path", default=None)
ap.add_argument("--K", type=int, default=50)
ap.add_argument("--n", default="1,2,3,5")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--seeds", type=int, default=3)
args = ap.parse_args()

d = load_dataset(args.dataset, args.mnist_path)
Xtr, Xte = to_bipolar_gray(d["x_train"]), to_bipolar_gray(d["x_test"])
ytr, yte = d["y_train"], d["y_test"]
D = Xtr.shape[1]
print(f"dataset={args.dataset} (D={D}), {len(Xtr)} train, {len(Xte)} test, K={args.K}, "
      f"epochs={args.epochs}, batch={args.batch}, lr={args.lr}, beta={args.beta}, seeds={args.seeds}")
acc_c = np.mean(nearest_centroid_predict(Xtr, ytr, Xte) == yte)
acc_l = np.mean(softmax_regression_fit_predict(Xtr, ytr, Xte) == yte)
print(f"reference: nearest centroid {acc_c:.4f}   softmax regression {acc_l:.4f}")
print(f"{'model':<14}{'params':>9}  {'test_acc (mean +/- std over seeds)':>36}  final_train_acc")
for n in [int(v) for v in args.n.split(",")]:
    te, tr = [], []
    for seed in range(args.seeds):
        try:
            clf = DenseAMClassifier(D, 10, K=args.K, n=n, beta=args.beta, rng=seed)
            h = clf.fit(Xtr, ytr, epochs=args.epochs, batch=args.batch, lr=args.lr, rng=seed,
                        verbose=False)
            te.append(float(np.mean(clf.predict(Xte) == yte)))
            tr.append(h[-1][2])
        except FloatingPointError:
            te.append(float("nan"))
            tr.append(float("nan"))
    te, tr = np.array(te), np.array(tr)
    collapsed = int(np.sum(tr < 0.2))   # final train accuracy near chance: training failed without NaN
    print(f"{'2016 n=' + str(n):<14}{args.K * (D + 10):>9d}  {np.nanmean(te):>14.4f} +/- {np.nanstd(te):.4f}"
          f"  (nan: {int(np.isnan(te).sum())}, collapsed: {collapsed})   {np.nanmean(tr):.4f}", flush=True)
