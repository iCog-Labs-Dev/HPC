"""NumPy predictive coding for column-oriented classification datasets."""

from .data import load_mnist, prepare_mnist
from .network import XavierInitializer, initialize, sigmoid, softmax
from .core import (
    output_logit_gradient, compute_errors, compute_cost, compute_energy,
    predict, inference, parameter_gradients,
)
from .optimization import weight_update
from .training import mini_batches, evaluate, pc_model

__all__ = [
    "load_mnist", "prepare_mnist", "XavierInitializer", "initialize", "sigmoid",
    "softmax", "predict", "output_logit_gradient",
    "compute_errors", "compute_cost", "compute_energy", "inference",
    "parameter_gradients", "weight_update",
    "mini_batches", "evaluate", "pc_model",
]
