# hopfield_1982_1984_2016

Three Hopfield models implemented in NumPy and compared under one protocol, on synthetic patterns and on image data:

| Year | Model | Role here | Module |
|---|---|---|---|
| 1982 | Two-state neurons, Hebbian storage, asynchronous updates | classical | `classical.py` |
| 1984 | Graded-response neurons, continuous dynamics `C du/dt = T V - u/R` | classical, realistic | `graded.py` |
| 2016 | Dense associative memory, energy `E = -sum_mu F(xi_mu . s)` | modern | `dense.py`, `dam_classifier.py` |

This folder is self-contained and leaves `numpy_predictive_coding/` untouched. Text output only; no plots.

## Models

- **1982:** `T_ij = (1/N) sum_mu xi_i xi_j`, `T_ii = 0`; `s_i <- sign(sum_j T_ij s_j)`; `E = -1/2 s.T.s`. An optional `center=True` (covariance rule) is an extension, not part of the paper.
- **1984:** `V_i = tanh(gain * u_i)`, RK4 integration of Eq. 5 until `max |du/dt| < tol`. The energy uses `-I.V` (the printed Eq. 7 has `+I.V`, which contradicts Eq. 8).
- **2016, pattern storage:** `E(s) = -sum_mu F(xi_mu . s)` with `F(x) = x^n` (`poly`) or `max(x,0)^n` (`rectified`). Update: `s_i <- sign(sum_mu [F(xi_i + sum_{j!=i} xi_j s_j) - F(-xi_i + sum_{j!=i} xi_j s_j)])`, i.e. the sign that gives the lower energy, so the energy never increases. `n = 2` is the 1982 network (tested to rounding error).
- **2016, trained classifier:** K memory units with weights over pixels and over label neurons; label response = energy drop when the label neuron switches to +1 with the other labels at -1; softmax cross-entropy; Adam; hand-written gradients checked against finite differences.

The 2016 equations are written from the published description, not copied from the paper. Check them against Krotov and Hopfield (2016) before quoting results.

## Layout

```
hopfield_1982_1984_2016/
  src/hfcompare/    classical.py graded.py dense.py dam_classifier.py retrievers.py
                    patterns.py data.py baselines.py optim.py
  experiments/      exp1 ... exp6, common.py
  tests/            equivalence, energy descent, gradients, data
  run_all.sh        runs everything, writes results/*.txt
```

## Install and run

```bash
cd hopfield_1982_1984_2016
pip install -e ".[dev,digits]"      # digits needs scikit-learn (bundled 8x8 digits, offline)
pytest
./run_all.sh digits quick           # about a few minutes
./run_all.sh mnist                  # needs data/mnist.npz or internet; slow
```

MNIST is read from `--mnist-path`, `data/mnist.npz`, or the cache used by `numpy_predictive_coding` (`<tmp>/mnist_pc_simple/mnist.npz`), otherwise downloaded from the Keras URL. All random generators are seeded.

## Experiments, hypotheses and preliminary results

Synthetic results (exp 1 to 4) are from quick runs with 15 trials per cell, so standard errors are large (up to about 0.13). Digit results use 40 test images (exp 5) and 1 seed (exp 6). The MNIST results use 100 test images (exp 5) and 1 seed, 10 epochs, untuned hyperparameters (exp 6). Raw outputs are in `results/`. Rerun with larger settings before drawing final conclusions.

### Exp 3: exact relations (synthetic)
Dense `n = 2` equals 1982: the dense field equals `(4/N)` times the Hebbian field, and `E_dense = (2 N E_1982 - P N)/N^2`; both hold to about 1e-17. Energy never increases along 1982, 1984 and 2016 runs. Of 45 strictly stable 1982 fixed points (N = 60, P = 4), the number retained as minima of the 1984 model rises with gain: 8/45 at gain 2, 22/45 at 10, 32/45 at 50, 45/45 at 200 (none at gain 0.5 and 1).

### Exp 1: capacity (synthetic, N = 100, 10% cue noise, success = overlap >= 0.99)
Hypothesis: 1982 and 1984 fail beyond about 0.14 N patterns; dense networks store far more.
Capacity P* (largest P with success >= 0.9, grid 5 to 400): 1982: 5, 1984 (gain 20): 10, 2016 n=2: 5, n=3: 200, n=4: 400, n=6: 400 (the largest P tested, so those two are lower bounds). 1982 and 2016 n=2 give identical rates in every cell, as the equivalence requires. Matches the hypothesis.

### Exp 2: cue noise (synthetic)
At P = 10 all models recall up to 20% flips; at 30% flips 1982 drops to 0.40 while n = 3, 4, 6 stay at 1.00. At P = 40 (above classical capacity) 1982, 1984 and n = 2 never succeed, while n >= 3 succeed up to 30% flips (all n = 3, 4, 6 fall at 40%).

### Exp 4: correlated patterns (synthetic, N = 100, P = 10)
Hypothesis: correlation hurts 1982 and the dense network tolerates more of it. Success rates as the mean pairwise overlap grows from 0 to 0.66:

| mean overlap | 1982 | 1982+centered | 1984 | 2016 n=3 | 2016 n=6 |
|---|---|---|---|---|---|
| -0.01 | 1.00 | 0.47 | 0.93 | 1.00 | 1.00 |
| 0.04 | 0.80 | 0.27 | 0.93 | 1.00 | 1.00 |
| 0.17 | 0.20 | 0.00 | 0.00 | 1.00 | 1.00 |
| 0.36 | 0.00 | 0.00 | 0.00 | 0.13 | 1.00 |
| 0.66 | 0.00 | 0.00 | 0.00 | 0.00 | 0.13 |

Correlation degrades every model, and higher n shifts the failure point to higher correlation. Real images have mean overlap well above 0.36 (0.74 for MNIST digit prototypes in our earlier test).

### Exp 5: associative memory on images
Store m images, cue with a test image, predict the label of the stored image closest to the final state. "Nearest stored" applies the same readout to the raw cue with no dynamics, so it is the reference for what the network dynamics add or remove. Hypothesis: the dense energy sharpens toward winner-take-all as n grows, so large n approaches the reference, while 1982 (= dense n=2) is pulled to common states by the correlation of real images.

8x8 digits (N = 64, 40 test images, s.e. about 0.04 to 0.08), m = 200 stored, accuracy:

| model | clean | 10% flips | 20% flips | bottom half erased |
|---|---|---|---|---|
| nearest stored (no dynamics) | 0.950 | 0.825 | 0.750 | 0.500 |
| 1982 | 0.150 | 0.150 | 0.150 | 0.150 |
| 1982+centered | 0.400 | 0.250 | 0.150 | 0.200 |
| 1984 (gain 10) | 0.150 | 0.150 | 0.150 | 0.150 |
| 1984+centered | 0.350 | 0.275 | 0.375 | 0.175 |
| 2016 n=2 | 0.150 | 0.150 | 0.150 | 0.150 |
| 2016 n=4 | 0.200 | 0.125 | 0.175 | 0.100 |
| 2016 n=8 | 0.450 | 0.375 | 0.350 | 0.175 |
| 2016 n=16 | 0.925 | 0.775 | 0.700 | 0.450 |
| 2016 n=32 | 0.925 | 0.875 | 0.650 | 0.425 |

MNIST (N = 784, 100 test images, s.e. about 0.05), m = 200 stored, accuracy:

| model | clean | 10% flips | 20% flips | bottom half erased |
|---|---|---|---|---|
| nearest stored (no dynamics) | 0.790 | 0.740 | 0.740 | 0.310 |
| 1982 | 0.120 | 0.120 | 0.120 | 0.120 |
| 1982+centered | 0.180 | 0.180 | 0.170 | 0.120 |
| 1984 (gain 10) | 0.120 | 0.120 | 0.120 | 0.120 |
| 1984+centered | 0.170 | 0.180 | 0.170 | 0.120 |
| 2016 n=2 | 0.120 | 0.120 | 0.120 | 0.120 |
| 2016 n=4 | 0.120 | 0.120 | 0.120 | 0.120 |
| 2016 n=8 | 0.120 | 0.120 | 0.120 | 0.120 |
| 2016 n=16 | 0.190 | 0.180 | 0.180 | 0.120 |
| 2016 n=32 | 0.600 | 0.640 | 0.610 | 0.190 |

Interpretation:
- 1982, 1984 and dense n <= 8 give the same accuracy in every condition (0.120 on MNIST, 0.150 on digits at m = 200). That is the pattern expected if every cue ends in one common state; this was not checked directly. 1982 and 2016 n=2 agree exactly, as the equivalence requires.
- Dense networks recover accuracy only at large n. On the 8x8 digits n = 16 already matches the reference (0.925 vs 0.950). On MNIST, n = 16 still fails and n = 32 reaches 0.600 against 0.790, so more pixels and stronger correlation need a higher n. Larger n (for example 64) was not tested.
- With the same qualification, dense networks at large n behave like nearest-pattern retrieval; none exceeds the reference, and erasure of half the image is handled no better than by the reference.
- The centered rule removes part of the collapse (0.17 to 0.40) but is far below the reference. Results at m = 10 and 50 are in `results/`.

### Exp 6: trained dense classifier (single seed, untuned)
Reference accuracies: nearest centroid and softmax regression.

| dataset | centroid | softmax reg. | n=1 | n=2 | n=3 | n=5 |
|---|---|---|---|---|---|---|
| 8x8 digits (K=50, 8 epochs) | 0.898 | 0.956 | 0.963 | 0.957 | 0.970 | 0.932 |
| MNIST (K=100, 10 epochs) | 0.820 | 0.895 | 0.923 | 0.953 | 0.892 | 0.098 |

On MNIST, n = 2 scores 0.953, above both references. n = 5 collapsed to chance (final train accuracy 0.099) with lr 0.003 and beta 1, and n = 3 reached a lower train accuracy (0.895) than n = 2 (0.960), which points to an optimization problem and not to a limit of the model; this was not tested. No claim about the effect of the order n on MNIST is supported by this single untuned run. A learning-rate and beta search per n, several seeds and gradient clipping are the next steps.

## Overall

Synthetic patterns: the dense network stores far more patterns than the classical networks, tolerates more cue noise and more correlation, and with n = 2 reduces exactly to the 1982 network. The 1984 graded model matches 1982 at high gain. Real images: the classical networks fail because the images are strongly correlated; dense networks recover only at large n, then act like nearest-pattern retrieval. Learned memories (exp 6) classify MNIST at 0.953 for n = 2, but the higher orders were not trained successfully here.

## Limitations

- Binarized pixels and a fully connected network ignore image geometry.
- Dense pattern storage at large n acts like nearest-pattern lookup; its cost grows with the number of stored patterns.
- The trained classifier is a different object from the storage memory (exp 5); both share the energy `F(xi . s)`.
- Hyperparameters for exp 6 were checked on the 8x8 digits only; they fail for n = 5 on MNIST.
- MNIST exp 5 uses 100 test images and exp 6 one seed; both need larger runs.

## Relation to existing work

`hopfield_comparison/` (Yeabsira Nigusse) compares classical Hopfield networks with Hebbian
and Storkey learning against a continuous modern Hopfield network with softmax retrieval.
This folder covers different models (1982 two-state, 1984 graded response, 2016 dense
associative memory) and image experiments, and does not modify that folder.
