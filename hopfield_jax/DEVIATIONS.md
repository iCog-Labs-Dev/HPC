# Design Decisions, Deviations, and Paper Errata

## Design Decisions (D1–D16)

- **D1 (Tie rule):** When a unit's local field or energy gap equals `0`, the unit keeps its current state (`±1`).
- **D2 (Asynchronous sweep order):** Each sweep visits all `N` units once in a uniform random permutation (`jax.random.permutation`).
- **D3 (Complement counting):** Unless explicitly testing exact sign recovery (`exact_all_units`), overlap-based recall (`best_match`, `recalled`) uses `|overlap|` so stored complements `-\xi^\mu` are tracked separately in `complement_report` / `outcome_census`.
- **D5 (Interface coding):** All models expose a `±1` float interface with samples as rows `(B, N)`; `0/1` coding in Hopfield (1982) is mapped via an exact bias equivalence.
- **D6 (1984 weight normalization):** `Hopfield1984.fit` defaults to `T = (Xi^T Xi - K I) / N` so gain $\lambda$ is dimensionless across `N`.
- **D7 (1984 initialization):** Cues are mapped to initial potentials via `g^{-1}(\kappa s) / \lambda` (`mode="state"`) or `input_scale * s` (`mode="input"`).
- **D8 (2016 temperature scaling):** `classify_feedforward` evaluates `(2n/T) F(x/T, n-1)` to prevent overflow at large `n`.
- **D9–D10 (2016 training):** Memories are initialized from $\mathcal{N}(-0.3, 0.3)$ clipped to `[-1, 1]` and trained with class-balanced minibatches.
- **D11–D12 (Cost & parameter accounting):** `n_params` counts independent stored parameters (`N(N-1)/2` for pairwise `T`, `K*N` for memory-bank models); `cost_to_solution` computes `steps * N * cost_per_update(K)` in float64.
- **D13 (2017 log-energy & max-shift):** `exp(784)` overflows both float32 and float64. `ExpDenseAM.site_gap` uses a max-shifted exponent (identical sign to Eq. 1) and `ExpDenseAM.energy` returns `-(1/beta) * logsumexp(beta * xi @ s)` (monotone transform of `-sum exp(beta * xi @ s)`). Literal `energy_paper` is retained for small-`N` unit tests.
- **D14 (Exponential MAC convention):** One `exp` evaluation is billed as `exp_macs = 8.0` MACs (configurable); wall-clock throughput is always reported alongside MACs.
- **D15 (2017 dynamics):** Demircigil et al. (2017) state asynchronous sweeps in prose while proving Theorem 1.3 for a single parallel evaluation. Both `dam17_async` and `dam17_par1` (plus iterated `dam17_par`) are implemented and reported.
- **D16 (2017 inverse temperature `beta`):** Demircigil et al. (2017) fix $\beta = 1$. `ExpDenseAM` accepts $\beta > 0$ so 2017 and JKU can be compared at matched $\beta$; $\beta = 1$ is always the primary row and $\beta$ sweeps are labeled as extensions.

## Paper Errata & Structural Clarifications

1. **Demircigil et al. (2017) Theorem 1.3 (parallel vs. asynchronous):** The proof evaluates $T_i(\tilde{\xi}^\mu)$ at the same corrupted state $\tilde{\xi}^\mu$ for every unit $i$ (one parallel step), whereas the prose describes updating neurons one by one.
2. **Demircigil et al. (2017) Theorem 1.2 (tensor vs. factorized):** Theorem 1.2 is proved for the $n$-body tensor update $\text{sgn}\sum_\mu \xi_i^\mu (\xi^\mu \cdot \sigma)^{n-1}$ (which includes unit $i$'s self-term), not for the factorized energy-difference `DenseAM` rule of Krotov & Hopfield (2016). `tensor_rule_step` implements Theorem 1.2 separately.
3. **Ramsauer et al. (2021) static layer self-term:** The official `hflayers.Hopfield` layer computes $o = X^\top \text{softmax}(\beta X s)$ (self-included). By the exact identity $\text{sgn}(\text{gap}_i) = \text{sgn}(o_i - s_i \tanh\beta)$, the 2017 parallel update is the JKU mixture shifted by $-s_i \tanh\beta$. On clamped XOR/parity tasks, this self-term causes one-pass JKU to return chance accuracy (~50%) while 2017 solves at 100%.
