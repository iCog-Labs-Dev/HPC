"""Uniform interface: build a retrieval function for any of the three models.

A spec is a dict: {"model": "1982"|"1984"|"2016", ...options}
  1982: center (bool)
  1984: gain (float), center (bool)
  2016: n (int), kind ("poly"|"rectified")
make_retriever(spec, patterns) -> function(x, rng) returning the final +/-1 state.
"""
import numpy as np

from .classical import HopfieldClassical
from .dense import DenseAssociativeMemory
from .graded import HopfieldGraded


def spec_label(spec):
    m = spec["model"]
    c = "+centered" if spec.get("center") else ""
    if m == "1982":
        return f"1982{c}"
    if m == "1984":
        return f"1984(g={spec.get('gain', 10.0):g}){c}"
    return f"2016(n={spec.get('n', 3)})" + ("" if spec.get("kind", "poly") == "poly" else "r")


def make_retriever(spec, patterns):
    m = spec["model"]
    if m == "1982":
        net = HopfieldClassical(patterns, center=spec.get("center", False))
        return lambda x, rng=None: net.run(x, max_sweeps=50, rng=rng)[0]
    if m == "1984":
        T = HopfieldClassical(patterns, center=spec.get("center", False)).T
        net = HopfieldGraded(T, gain=spec.get("gain", 10.0))
        return lambda x, rng=None: net.run(x, dt=spec.get("dt", 0.1),
                                           max_steps=spec.get("max_steps", 3000))[0]
    if m == "2016":
        net = DenseAssociativeMemory(patterns, n=spec.get("n", 3), kind=spec.get("kind", "poly"))
        return lambda x, rng=None: net.run(x, max_sweeps=50, rng=rng)[0]
    raise ValueError(f"unknown model {m!r}")
