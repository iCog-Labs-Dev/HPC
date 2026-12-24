# hopfield_jax Architecture & Paper-to-Code Map

## 1. Core Design

All five associative-memory models implement the `AssociativeMemory` protocol (`core/interface.py`) and return a standardized `RecallResult` pytree (`state`, `energy`, `steps`, `converged`, `aux`).

- **Interface coding:** strictly `±1` float arrays, samples as rows `(B, N)`.
- **Shared asynchronous driver (`core/dynamics.py`):** discrete models (`Hopfield1982`, `DenseAM`, `ExpDenseAM`) supply a pure 3-function `AsyncSpec(init_cache, site_gap, update_cache)` executed via `async_sweep`, `async_run`, and `batch_recall`.
- **Paired-input fairness:** deterministic PRNG keys derived via `make_key(seed, N, K, trial, tag)` ensure every model variant sees identical patterns and cues.
- **Optional PyTorch boundary:** `JKUHopfield` imports the official `hflayers.Hopfield` lazily and wraps it in `jax.pure_callback(..., vmap_method="sequential")`, keeping the core `.[hopfield]` extra completely torch-free.

## 2. Paper-to-Code Map

### Hopfield (1982) — `models/hopfield_1982.py`
| Paper Equation / Concept | Implementation |
|---|---|
| Eq. 2 Hebbian storage $T_{ij} = \sum_\mu \xi_i^\mu \xi_j^\mu$ ($T_{ii}=0$) | `hebbian_T`, `Hopfield1982.fit` |
| Eq. 1 Asynchronous threshold update | `Hopfield1982.async_spec` + `core.dynamics.async_run` |
| Eq. 7 Lyapunov energy $-\frac{1}{2} s^\top T s - b^\top s$ | `Hopfield1982.energy` |
| Eq. 10 First-step Gaussian error rate $\Phi(-1/\sqrt{\alpha})$ | `p_error_theory`, `noise_statistics` |

### Hopfield (1984) — `models/hopfield_1984.py`
| Paper Equation / Concept | Implementation |
|---|---|
| Eq. 5 RC charging ODE $C \frac{du}{dt} = T V - u/R + I$ | `Hopfield1984.rhs`, `core.dynamics.run_to_equilibrium` |
| Eq. 11/14 Lyapunov energy with integral term | `Hopfield1984.energy`, `Hopfield1984.integral_term` |
| Eq. 13 Gain scaling $V = g(\lambda u)$ | `Hopfield1984.output` (`atan` / `tanh`) |
| High-gain corner correspondence | `stable_state_correspondence`, `corner_agreement` |

### Krotov & Hopfield (2016) — `models/hopfield_2016.py`, `hopfield_2016_train.py`
| Paper Equation / Concept | Implementation |
|---|---|
| Eq. 2 Dense AM energy $-\sum_\mu F(\xi^\mu \cdot s)$ | `DenseAM.energy` (`power` / `rect`) |
| Eq. 4 Energy-difference async update | `DenseAM.async_spec` |
| Eq. 5–6 Noise variance & error-free capacity | `theory_stats`, `capacity_error_free` |
| Eq. 9–11 Feedforward / one-step classifier duality | `classify_onestep`, `classify_feedforward`, `classify_settle` |
| Appendix A Normalized-momentum training | `hopfield_2016_train.train_step`, `train` |

### Demircigil et al. (2017) — `models/hopfield_2017.py`
| Paper Equation / Concept | Implementation |
|---|---|
| Eq. 1 Exponential energy-difference update $F(x) = e^{\beta x}$ | `ExpDenseAM.site_gap` (max-shifted), `ExpDenseAM.async_spec` |
| Theorem 1.2 $n$-body tensor dynamics (self-included) | `tensor_rule_step`, `tensor_capacity_constant` |
| Theorem 1.3 One parallel step & rate $\alpha(\rho) = I(1-2\rho)/2$ | `ExpDenseAM.parallel_step`, `rate_I`, `alpha_bound`, `k_bound` |
| Remark 1.4 All-patterns-fixed bound $2^{N/2}$ | `k_all_stable`, `paper_2017.remark14_all_fixed` |
| Section 2.3 Bridge to JKU: $\text{sgn}(o_i - s_i \tanh\beta)$ | `parallel_step_closed_form`, `mixture_closed_form` |

### Ramsauer et al. (2021, JKU) — `models/hopfield_jku.py`
| Paper Equation / Concept | Implementation |
|---|---|
| Eq. 2 Modern Hopfield energy | `ramsauer_energy`, `JKUHopfield.energy` |
| Eq. 3 One-step update $X^\top \text{softmax}(\beta X s)$ | Official `hflayers.Hopfield` via `JKUHopfield.mixture` |
| Eq. 5 Pattern separation $\Delta_i$ | `separation`, `core.metrics.separation_stats` |
| Theorem 5 (Eq. 8) Retrieval error upper bound | `retrieval_error_bound` |
