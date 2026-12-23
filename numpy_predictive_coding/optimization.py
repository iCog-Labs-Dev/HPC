"""Mini-batch gradient descent."""


def weight_update(parameters, grads, weight_rate=0.001):
    """Apply one gradient step to all weights and biases in place."""
    for name, value in parameters.items():
        value -= weight_rate * grads["d" + name]
    return parameters
