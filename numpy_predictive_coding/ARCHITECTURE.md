# Predictive coding network architecture and mathematical foundations

## Architecture

The default MNIST network has four layers counting the input, with three
trainable affine transformations and two hidden layers. A batch of $B$ images
is represented by $X \in \mathbb{R}^{784 \times B}$, with each standardized
$28 \times 28$ image flattened into a column. The one-hot label matrix
$Y \in \mathbb{R}^{10 \times B}$ uses the same column order. Bias columns are
broadcast across the batch.

| Layer | Width | Weight shape | Bias shape | Activation |
| --- | ---: | --- | --- | --- |
| Input | 784 | — | — | Standardized pixel values |
| Hidden 1 | 256 | `W1` (256 × 784) | `b1` (256 × 1) | Sigmoid |
| Hidden 2 | 64 | `W2` (64 × 256) | `b2` (64 × 1) | Sigmoid |
| Output | 10 | `W3` (10 × 64) | `b3` (10 × 1) | Softmax over classes |

The default model has 217,728 weights and 330 biases, for 218,058 trainable
scalars. The hidden widths can be set with `--h1` and `--h2`. In the general
training API, the feature and label arrays determine the input and output widths.
Each weight matrix has shape `(next_width, previous_width)`.

The sigmoid is $\sigma(z) = 1/(1+e^{-z})$, with derivative
$\sigma'(z) = \sigma(z)(1-\sigma(z))$. Softmax is applied independently to
each sample column. For a logit vector $z$, the implementation computes it
with $c=\max_k z_k$ for numerical stability.

$$
\mathrm{softmax}(z)_i = \frac{\exp(z_i-c)}{\sum_k \exp(z_k-c)}.
$$

## Weight and hidden-state initialization

By default, `initialize` uses a NumPy random generator seeded with `0` and
draws the weights with Xavier (Glorot) normal initialization. Let $n_{\mathrm{in}}$
and $n_{\mathrm{out}}$ be the layer's input and output widths, and $g$ its
initialization gain, which defaults to $1$. Each weight is drawn from a normal
distribution with zero mean and standard deviation
$g\sqrt{2/(n_{\mathrm{in}}+n_{\mathrm{out}})}$. The optional uniform variant
draws from $[-a,a]$, where $a=g\sqrt{6/(n_{\mathrm{in}}+n_{\mathrm{out}})}$.
Weights are stored as `float32` and biases start as `float32` zeros. The training
API can also start from a `float32` copy of supplied parameters.

Each batch starts with independent random entries in both hidden layers,
drawn uniformly from $[0,1)$. Both hidden errors can be nonzero immediately.

## Prediction errors and energy

During training inference, $X$, $Y$, and the parameters are held fixed. At the
current hidden states, `compute_errors` computes the layer predictions
$\mu_1,\mu_2$, the hidden residuals $e_1,e_2$, and the output logit derivative
$\delta_3$ (`dZ3` in the code).

$$
\begin{aligned}
\mu_1 &= \sigma(W_1 X + b_1), & e_1 &= H_1 - \mu_1, \\
\mu_2 &= \sigma(W_2 H_1 + b_2), & e_2 &= H_2 - \mu_2, \\
\widetilde Z_3 &= W_3 H_2 + b_3, & p &= \mathrm{softmax}(\widetilde Z_3), \\
\delta_3 &= p - Y.
\end{aligned}
$$

For sample column $j$, let $e_{1,j}$ and $e_{2,j}$ be column $j$ of the two
hidden residual matrices. The energy combines two squared prediction penalties
and a softmax cross-entropy term. Its unclipped form underlies the training
derivatives.

$$
E_j = \frac{1}{2}\left(\lVert e_{1,j}\rVert_2^2 + \lVert e_{2,j}\rVert_2^2\right)
      - \sum_{k=1}^{10} Y_{kj}\log p_{kj}.
$$

`compute_energy` averages the energy over samples and clips the probabilities
inside the logarithm to $[10^{-7},1]$. Training uses the standard derivative
of unclipped softmax cross-entropy, $p-Y$, independently of the clipping in
the reported loss.

## Hidden-state inference

The hidden states are updated by gradient descent on the sum of the per-sample
energies. Because each column is a separate sample, the activity updates have
no batch-size divisor. With $\odot$ denoting elementwise multiplication, the
hidden-state gradients used by `inference` are

$$
\begin{aligned}
G_{H_1} &= e_1 - W_2^\top\left[e_2 \odot \mu_2 \odot (1-\mu_2)\right], \\
G_{H_2} &= e_2 + W_3^\top\delta_3.
\end{aligned}
$$

Each step computes both gradients from the same current states and then applies
the two updates simultaneously. The default is 20 steps at activity learning
rate $\eta_H=0.05$.

$$
H_1 \leftarrow H_1 - \eta_H G_{H_1}, \qquad
H_2 \leftarrow H_2 - \eta_H G_{H_2}.
$$

The updated states are unconstrained, so they can leave the sigmoid's output
range. Inference recomputes all errors at the final states before learning.

## Weight and bias gradients

`parameter_gradients` differentiates the mean energy with the final inferred
states held fixed. The local preactivation derivatives for the first two layers
come from their squared prediction errors. The output uses $\delta_3=p-Y$
from those same final states.

$$
\delta_1 = -e_1 \odot \mu_1 \odot (1-\mu_1), \qquad
\delta_2 = -e_2 \odot \mu_2 \odot (1-\mu_2).
$$

Let $U_0=X$, $U_1=H_1$, and $U_2=H_2$. For each layer $\ell \in \{1,2,3\}$,
the parameter gradients are

$$
\nabla_{W_\ell}\overline E = \frac{\delta_\ell U_{\ell-1}^{\top}}{B}, \qquad
\nabla_{b_\ell}\overline E = \frac{\delta_\ell \mathbf{1}_B}{B}, \qquad
\overline E = \frac{1}{B}\sum_{j=1}^B E_j,
$$

where $\mathbf{1}_B$ is a column vector of ones. Each gradient has the same
shape as its parameter. The divisor is the actual number of samples, including
for the final partial batch.

## Mini-batch gradient descent

After inference, `weight_update` applies the batch gradient $g_t$ to each
weight and bias using the learning rate $\eta_W$ (default 0.001).

$$
\theta_{t+1} = \theta_t - \eta_W g_t
$$

## Evaluation and prediction

Prediction uses the same hidden-state updates with $\delta_3=0$, so labels
cannot influence the inferred states. All examples start from the same seeded
random pair of hidden vectors. After relaxation, `predict` selects the class
with the largest probability in each column of $p$. Only then does `evaluate`
use the labels to score the predictions.
For $N$ examples, the reported metrics are

$$
\begin{aligned}
\mathrm{CE} &= -\frac{1}{N}\sum_{j=1}^{N}\sum_{k=1}^{10}
Y_{kj}\log\left(\mathrm{clip}(p_{kj},10^{-7},1)\right), \\
\mathrm{Accuracy} &= \frac{1}{N}\sum_{j=1}^{N}
\mathbf{1}\!\left[\widehat y_j = \arg\max_k Y_{kj}\right].
\end{aligned}
$$

Each example contributes equally. The evaluator weights each batch's mean loss
by its size and sums correct predictions before dividing by $N$. Training records
metrics on the full training split before the first update (epoch zero)
and after each epoch. The MNIST CLI evaluates the held-out test split once after
training. Both splits use the fixed preprocessing $(x/255-0.1307)/0.3081$.

## Implementation references

| Source | Details |
| --- | --- |
| [network.py](network.py) | Initialization and activations |
| [core.py](core.py) | Prediction errors, energy, hidden-state inference, class prediction, and parameter gradients |
| [optimization.py](optimization.py) | Gradient descent |
| [training.py](training.py) | Mini-batch training, metric aggregation, and history |
| [data.py](data.py), [train_mnist.py](../train_mnist.py) | MNIST preprocessing, CLI defaults, and test evaluation |
