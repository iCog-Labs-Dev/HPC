import numpy as np
import pytest

from numpy_predictive_coding import weight_update


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gradient_descent(dtype):
    parameters = {"W1": np.array([[2, -1]], dtype=dtype),
                  "b1": np.array([[3]], dtype=dtype)}
    grads = {"dW1": np.array([[4, -2]], dtype=dtype),
             "db1": np.array([[1]], dtype=dtype)}
    assert weight_update(parameters, grads, 0.25) is parameters
    np.testing.assert_array_equal(parameters["W1"], [[1, -0.5]])
    np.testing.assert_array_equal(parameters["b1"], [[2.75]])

    # A zero gradient leaves parameters unchanged even after a nonzero step.
    weight_update(parameters, {key: np.zeros_like(g) for key, g in grads.items()})
    np.testing.assert_array_equal(parameters["W1"], [[1, -0.5]])
    np.testing.assert_array_equal(parameters["b1"], [[2.75]])
