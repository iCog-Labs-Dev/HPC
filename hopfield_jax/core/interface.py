"""Common AssociativeMemory protocol and RecallResult pytree contract.

Conventions enforced by every model implementing AssociativeMemory:
1. Interface coding is strictly +/-1 floats with samples as rows (B, N) (Decision D5).
2. Ties (gap == 0) keep the current state (Decision D1).
3. ``converged == True`` certifies an exact fixed point (discrete models) or
   ``max |dV/dt| < tol`` (continuous 1984 model).

Optional class attributes read via ``getattr`` by comparison experiments:
- ``family``: ``"pairwise" | "poly" | "exp"`` (used for config-driven K-grids).
- ``jittable``: ``bool`` (default ``True``; if ``False``, timing harnesses call
  ``recall`` eagerly instead of wrapping it in ``jax.jit``).
- ``DEFAULT_TEST_CONFIG``: minimal ``dict`` passed to ``build_model`` by contract tests.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Protocol, runtime_checkable

import jax


class RecallResult(NamedTuple):
    """Standardized output of ``AssociativeMemory.recall``.

    Attributes:
        state: Final +/-1 state array of shape ``(B, N)``.
        energy: Model energy evaluated at the final state, shape ``(B,)``.
        steps: Sweeps (discrete) or integrator steps (continuous), shape ``(B,)`` int32.
        converged: Boolean convergence flag per sample, shape ``(B,)`` bool.
        aux: Dictionary of model-specific auxiliary arrays (e.g. ``V``, ``u``, ``overlaps``).
    """

    state: jax.Array
    energy: jax.Array
    steps: jax.Array
    converged: jax.Array
    aux: dict[str, jax.Array]


@runtime_checkable
class AssociativeMemory(Protocol):
    """Protocol implemented by Hopfield 1982, 1984, 2016, 2017, and JKU models."""

    name: str

    @property
    def n_units(self) -> int:
        """Number of neurons N."""
        ...

    @classmethod
    def fit(cls, patterns: jax.Array, cfg: dict[str, Any]) -> AssociativeMemory:
        """Store ``(K, N)`` +/-1 patterns without mutating the input array."""
        ...

    def energy(self, s: jax.Array) -> jax.Array:
        """Compute scalar energy for a single state ``(N,)``."""
        ...

    def recall(
        self,
        cues: jax.Array,
        key: jax.Array,
        *,
        clamp: jax.Array | None = None,
        max_steps: int | None = None,
    ) -> RecallResult:
        """Run model dynamics from ``(B, N)`` (or ``(N,)``) cues."""
        ...

    def is_fixed_point(self, s: jax.Array) -> jax.Array:
        """Return scalar boolean indicating whether ``(N,)`` state is stable."""
        ...

    @property
    def n_params(self) -> int:
        """Number of independent stored parameters (Decision D12)."""
        ...

    def cost_per_update(self, K: int) -> float:
        """Multiply-accumulates for a single-unit update with ``K`` stored memories (D11)."""
        ...

    def describe(self) -> dict[str, Any]:
        """Return JSON-serializable hyperparameters for result metadata."""
        ...


ModelFactory = Callable[[dict[str, Any]], type[AssociativeMemory]]
