import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from numpy_predictive_coding import (
    output_logit_gradient, compute_errors, compute_cost,
    compute_energy, inference, parameter_gradients,
)


def central_difference(array, objective, epsilon=1e-5):
    """Differentiate a scalar objective while restoring each perturbed entry."""
    result = np.empty_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        try:
            array[index] = original + epsilon
            plus = objective()
            array[index] = original - epsilon
            minus = objective()
            result[index] = (plus - minus) / (2 * epsilon)
        finally:
            array[index] = original
    return result


def test_errors_use_current_hidden_states(problem):
    X, Y, parameters = problem
    H1, H2, _ = inference(X, Y, parameters, steps=0, rng=np.random.default_rng(5))
    errors = compute_errors(X, Y, parameters, H1, H2)
    mu2 = 1 / (1 + np.exp(-(parameters["W2"] @ H1 + parameters["b2"])))
    assert_allclose(errors["e1"], H1 - errors["mu1"])
    assert_allclose(errors["mu2"], mu2)
    assert_allclose(errors["e2"], H2 - mu2)
    assert_allclose(errors["Z3"], parameters["W3"] @ H2 + parameters["b3"])


def test_output_gradient_matches_unclipped_cross_entropy_derivative(problem):
    """Use moderate logits whose probabilities avoid the clipping boundary.

    Assert the mean-loss derivative (p - Y) / batch_size agrees with central
    finite differences of ordinary, unclipped cross-entropy.
    """
    _, Y, _ = problem
    logits = np.array([[0.3, -0.4, 0.5], [-0.2, 0.6, -0.1]])
    def probabilities():
        exps = np.exp(logits)
        return exps / exps.sum(axis=0)
    analytic = output_logit_gradient(Y, probabilities()) / Y.shape[1]
    numeric = central_difference(logits, lambda: -np.sum(Y * np.log(probabilities())) / Y.shape[1])
    assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("cache_key", ["p", "Z3"])
def test_cost_supported_cache_forms(cache_key):
    """Supply the same predictions as p, or logarithmic logits Z3.

    Assert each supported cache form gives the hand-calculated mean
    cross-entropy for the two target classes.
    """
    probabilities = np.array([[0.8, 0.25], [0.2, 0.75]])
    Y = np.eye(2)
    values = np.log(probabilities) if cache_key == "Z3" else probabilities
    assert_allclose(compute_cost(Y, {cache_key: values}), -(np.log(0.8) + np.log(0.75)) / 2)


def test_cost_clipping_and_energy():
    """Include a zero target probability and known nonzero hidden errors.

    Assert cross-entropy clips zero to 1e-7, and total energy adds half the
    squared hidden errors divided by the number of samples.
    """
    Y = np.eye(2)
    errors = {"p": np.array([[0., 0.], [1., 1.]]),
              "e1": np.array([[1., 2.]]), "e2": np.array([[3., 4.]])}
    expected_ce = -np.log(1e-7) / 2
    assert_allclose(compute_cost(Y, errors), expected_ce)
    assert_allclose(compute_energy(Y, errors), expected_ce + 0.5 * 30 / 2)


def test_random_initialization_and_first_step(problem):
    X, Y, parameters = problem
    rng = np.random.default_rng(7)
    reference = np.random.default_rng(7)
    for batch in range(2):
        H1, H2, errors = inference(X, Y, parameters, steps=0, rng=rng)
        assert_array_equal(H1, reference.random((4, 3)))
        assert_array_equal(H2, reference.random((2, 3)))
        assert np.any(errors["e1"]) and np.any(errors["e2"])
        if batch == 0:
            first, second, _ = inference(X, Y, parameters, steps=1,
                                               rng=np.random.default_rng(7))
            assert not np.array_equal(first, H1)
            assert not np.array_equal(second, H2)


def test_inference_simultaneous_updates_and_final_errors(problem):
    """Perturb both hidden layers and manually compute three relaxation steps.

    Assert inference matches updates computed from each step's old states,
    returns errors for the final states, lowers energy in this case, and
    leaves parameters unchanged.
    """
    X, Y, parameters = problem

    initial_parameters = {k: v.copy() for k, v in parameters.items()}
    H1, H2, _ = inference(X, Y, parameters, steps=0, rng=np.random.default_rng(7))
    initial_energy = compute_energy(Y, compute_errors(X, Y, parameters, H1, H2))
    for _ in range(3):
        mu1 = 1 / (1 + np.exp(-(parameters["W1"] @ X + parameters["b1"])))
        mu2 = 1 / (1 + np.exp(-(parameters["W2"] @ H1 + parameters["b2"])))
        exps = np.exp(parameters["W3"] @ H2 + parameters["b3"])
        p = exps / exps.sum(axis=0)
        g1 = H1 - mu1 - parameters["W2"].T @ ((H2 - mu2) * mu2 * (1 - mu2))
        g2 = H2 - mu2 + parameters["W3"].T @ (p - Y)
        H1, H2 = H1 - 0.01 * g1, H2 - 0.01 * g2
    actual1, actual2, errors = inference(X, Y, parameters, rng=np.random.default_rng(7), steps=3, activity_rate=0.01)
    assert_allclose(actual1, H1)
    assert_allclose(actual2, H2)
    for key, expected in compute_errors(X, Y, parameters, actual1, actual2).items():
        assert_allclose(errors[key], expected)
    assert compute_energy(Y, errors) < initial_energy
    for key in parameters:
        assert_array_equal(parameters[key], initial_parameters[key])



def test_inference_does_not_clip_activities(problem):
    """A large step can push both layers outside the initialization range."""
    X, Y, parameters = problem
    H1, H2, _ = inference(X, Y, parameters, steps=1, activity_rate=10,
                          rng=np.random.default_rng(7))
    for layer in (H1, H2):
        assert np.any((layer < 0) | (layer > 1))


def test_hidden_state_updates_match_energy_derivatives(problem):
    """Compare one inference step with finite differences at perturbed states.

    Assert both hidden-state update directions match energy derivatives
    multiplied by batch size, since inference uses per-example derivatives.
    """
    X, Y, parameters = problem
    H1, H2, _ = inference(X, Y, parameters, steps=0, rng=np.random.default_rng(7))
    objective = lambda: compute_energy(Y, compute_errors(X, Y, parameters, H1, H2))
    # Inference uses per-example derivatives, without the mean's 1 / batch_size.
    expected1 = central_difference(H1, objective) * X.shape[1]
    expected2 = central_difference(H2, objective) * X.shape[1]
    actual1, actual2, _ = inference(X, Y, parameters, rng=np.random.default_rng(7), steps=1, activity_rate=0.01)
    assert_allclose((H1 - actual1) / 0.01, expected1, rtol=1e-5, atol=1e-8)
    assert_allclose((H2 - actual2) / 0.01, expected2, rtol=1e-5, atol=1e-8)


def test_parameter_gradients_match_energy_derivatives(problem):
    """Hold perturbed hidden states fixed while varying each weight and bias.

    Assert every local gradient has its parameter's shape and matches central
    finite differences of mean energy away from probability clipping.
    """
    X, Y, parameters = problem
    H1, H2, _ = inference(X, Y, parameters, steps=0, rng=np.random.default_rng(3))
    objective = lambda: compute_energy(Y, compute_errors(X, Y, parameters, H1, H2))
    gradients = parameter_gradients(X, Y, parameters, H1, H2, compute_errors(X, Y, parameters, H1, H2))
    for name, value in parameters.items():
        numeric = central_difference(value, objective)
        assert gradients["d" + name].shape == value.shape
        assert_allclose(gradients["d" + name], numeric, rtol=1e-5, atol=1e-8)


def test_gradient_batch_averaging(problem):
    X, Y, parameters = problem
    H1, H2, errors = inference(X, Y, parameters, steps=0, rng=np.random.default_rng(3))
    gradients = parameter_gradients(X, Y, parameters, H1, H2, errors)
    for name in ("dW1", "db1", "dW2", "db2"):
        assert np.any(gradients[name])
    # Mean of per-sample gradients equals the full-batch result; covers size 1 too.
    per_sample = []
    for j in range(X.shape[1]):
        x, y, a, b = X[:, j:j+1], Y[:, j:j+1], H1[:, j:j+1], H2[:, j:j+1]
        per_sample.append(parameter_gradients(x, y, parameters, a, b, compute_errors(x, y, parameters, a, b)))
    for name in gradients:
        assert_allclose(gradients[name], np.mean([g[name] for g in per_sample], axis=0), atol=1e-15)
