# Hopfield networks explained

A Hopfield network stores patterns and tries to recover them from incomplete or noisy input. Imagine storing a black-and-white image, flipping a few pixels, and asking the network to reconstruct the original.

**Energy** assigns a number to the current state. **Retrieval** changes the state to find a better match. The two implementations in this module differ in how they represent memories and how they use similarity during retrieval.

| Model | What it stores | One retrieval step |
| --- | --- | --- |
| [Classical Hopfield](hopfield.py) | A matrix of connections between neurons | Update one binary neuron using its neighbors |
| [Modern Hopfield](modern_hopfield.py) | A matrix with one memory per row | Compute a weighted average of the memories |

Throughout this guide, $n$ is the number of features, $M$ is the number of memories, $x_\mu$ is memory $\mu$, and $q$ is the current query. We write vectors as columns.

## 1. How connections determine energy

In the classical network, each neuron has a state of $+1$ or $-1$. A positive weight favors two neurons having the same state. A negative weight favors opposite states. The magnitude tells us how strongly the connection favors that relationship.

For a symmetric weight matrix $W$ with zero diagonal, the total agreement score is

$$
S(q) = \sum_{i<j} W_{ij}q_iq_j.
$$

Energy is the negative of this score. The factor of $1/2$ compensates for counting each pair twice in the matrix product.

$$
E(q) = -S(q) = -\frac{1}{2}q^\top Wq.
$$

For example, let $W_{12}=2$, $W_{13}=-3$, and $W_{23}=3$.

| State | Pair contributions | Score | Energy |
| --- | --- | ---: | ---: |
| $(1,-1,1)$ | $-2-3-3$ | −8 | 8 |
| $(1,-1,-1)$ | $-2+3+3$ | 4 | −4 |

Flipping the third neuron satisfies both of its connections. The score rises by 12, so the energy falls by 12.

## 2. How the classical network learns and recalls

### Learning the weights

Hebbian learning strengthens connections between neurons that tend to activate together. With binary states encoded as $\pm1$, each memory contributes an outer product. Neurons with matching signs contribute $+1$ to their connection, and those with opposite signs contribute $-1$.

For a fresh network trained on all $M$ memories in one call, `Hopfield.train` computes

$$
W = \frac{1}{n}\left(\sum_{\mu=1}^{M} x_\mu x_\mu^\top - M I_n\right).
$$

Every outer product has ones on its diagonal. Subtracting $M I_n$ clears the diagonal, just as `np.fill_diagonal` does in the code. This prevents a neuron from reinforcing its own state.

### Recalling a pattern

The **local field** $h_i$ is the weighted input to neuron $i$. The network uses its sign to choose the next state, breaking ties in favor of $+1$.

$$
h_i = \sum_{j=1}^{n} W_{ij}q_j,
\qquad
q_i' =
\begin{cases}
+1 & h_i \ge 0, \\
-1 & h_i < 0.
\end{cases}
$$

In the example above, $h_3=(-3)(1)+(3)(-1)=-6$. The update therefore sets the third neuron to $-1$, exactly the flip that lowered the energy.

**Why does this work?** Only connections involving neuron $i$ can change their energy during this update. Summing their changes gives

$$
\Delta E = -(q_i'-q_i)h_i \le 0.
$$

When a neuron flips to align with a nonzero field, the energy decreases. A tie leaves it unchanged. `Hopfield.recall` visits every neuron once per sweep in random order, using each change immediately. The inequality relies on updating one neuron at a time. Updating all neurons simultaneously can produce cycles.

## 3. Where similarity enters the energy

Substitute the learned weights into the classical energy and use $q^\top q=n$ for binary states.

$$
\begin{aligned}
E(q)
&= -\frac{1}{2n}q^\top
\left(\sum_{\mu=1}^{M}x_\mu x_\mu^\top - M I_n\right)q \\
&= -\frac{1}{2n}\sum_{\mu=1}^{M}
(q^\top x_\mu)(x_\mu^\top q) + \frac{M}{2} \\
&= -\frac{1}{2n}\sum_{\mu=1}^{M}
(x_\mu^\top q)^2 + \frac{M}{2}.
\end{aligned}
$$

The two dot products are equal scalars. Their product is the **squared similarity** between the query and a memory. The constant $M/2$ shifts every binary state's energy equally, so it has no effect on which state has lower energy.

For binary patterns with $d$ mismatched bits, the dot product is $n-2d$. An exact match scores $n$, while a fully inverted pattern scores $-n$. Squaring gives both the same contribution to the energy.

### Why capacity is limited

The same substitution reveals how memories compete during recall.

$$
Wq = \frac{1}{n}\sum_{\mu=1}^{M}x_\mu(x_\mu^\top q) - \frac{M}{n}q.
$$

Each memory contributes a vector scaled by its overlap with the query. As more patterns share the same weights, accidental overlaps can push a neuron's field in the wrong direction. This interference is called **crosstalk**. Recall can settle into a local energy minimum that differs from the intended memory.

## 4. From squared similarities to softmax

Dense associative memory models explored higher powers of similarity and exponential scoring to give strong matches more influence. The modern implementation here uses softmax to turn exponential scores into weights.

Suppose one memory scores 90 and each of 999 others scores 5. The table compares their contributions before normalization.

| Scoring function | One strong match | 999 weak matches combined |
| --- | ---: | ---: |
| Square | $90^2 = 8{,}100$ | $999 \times 5^2 = 24{,}975$ |
| Exponential | $e^{90} \approx 1.22 \times 10^{39}$ | $999 e^5 \approx 1.48 \times 10^5$ |

Exponentiation makes the strongest match dominate in this example. The squared totals alone cannot predict classical recall because the directions of the memory vectors also matter.

### Modern energy and retrieval

Let $P$ contain the memories as rows and let $\beta>0$ control how strongly the network favors higher scores. `ModernHopfield.energy` computes

$$
E(q) = \frac{1}{2}\lVert q\rVert^2
- \frac{1}{\beta}\log\left(
\sum_{\mu=1}^{M} e^{\beta x_\mu^\top q}
\right).
$$

The quadratic term penalizes large query norms. The logarithmic term rewards strong matches. Differentiating the energy shows how the retrieval rule follows from it.

$$
\nabla E(q) = q - P^\top \operatorname{softmax}(\beta Pq).
$$

Subtracting this gradient from the current query gives one step of `ModernHopfield.recall`.

$$
\begin{aligned}
a_\mu &= \frac{e^{\beta x_\mu^\top q}}
{\sum_{\nu=1}^{M}e^{\beta x_\nu^\top q}}, \\
q' &= P^\top a = \sum_{\mu=1}^{M}a_\mu x_\mu.
\end{aligned}
$$

The weights are nonnegative and sum to one. A small $\beta$ spreads weight across memories. A large $\beta$ concentrates weight on the highest scores. If two memories tie for the top score, increasing $\beta$ still gives them equal weight.

The result is a continuous vector, so even binary memories can produce a blend. The modern model stores all $M$ patterns explicitly and compares the query with each one at every step. This makes selectivity adjustable, while storage and retrieval costs grow with the number of memories. Reliable recall still depends on how distinct the memories are and how noisy the query is.



- maybe my question keeps contine on the 2017 paper contibution and what it lacks and what the 2020 paper improved
- cuz if we get the exp energy calcualtion idk why we are still stack at binery

- how the modern or 2020 paper fixed that and make it suitable for neural network archtecure.