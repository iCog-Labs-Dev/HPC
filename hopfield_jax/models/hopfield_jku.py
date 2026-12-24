"""Official JKU Hopfield layer (Ramsauer et al., ICLR 2021) adapter for hopfield_jax.

Wraps the pinned ``hflayers.Hopfield`` PyTorch layer as a parameter-free static
associative memory behind the ``AssociativeMemory`` protocol. Nothing of the
JKU layer is re-implemented as the model under test; ``mixture_closed_form``
exists strictly for parity gate G-J1 and the Section 2.3 bridge tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError, distribution
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from hopfield_jax.core.interface import RecallResult

PINNED_COMMIT = "f56f929c95b77a070ae675ea4f56b6d54d36e730"


def _import_jku():
    """Import torch and official hflayers.Hopfield lazily with actionable error."""
    try:
        import torch
        from hflayers import Hopfield
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "hopfield_jku requires PyTorch and the official hopfield-layers package. "
            'Install the optional extra from the repository root: pip install -e ".[jku]"'
        ) from exc
    return torch, Hopfield


def jku_package_info() -> dict[str, Any]:
    """Return installed torch/hflayers versions and pinned-commit verification."""
    info: dict[str, Any] = {
        "torch_version": None,
        "hflayers_version": None,
        "upstream_commit": None,
        "pinned_commit": PINNED_COMMIT,
        "commit_matches_pin": False,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
    except ModuleNotFoundError:
        pass
    try:
        pkg = distribution("hopfield-layers")
        info["hflayers_version"] = pkg.version
        raw = pkg.read_text("direct_url.json") or "{}"
        commit = json.loads(raw).get("vcs_info", {}).get("commit_id")
        info["upstream_commit"] = commit
        info["commit_matches_pin"] = commit == PINNED_COMMIT
    except PackageNotFoundError:
        pass
    return info


@lru_cache(maxsize=32)
def _cached_official_layer(beta: float, update_steps_max: int = 0):
    """Build and cache the parameter-free static official hflayers.Hopfield layer."""
    _, Hopfield = _import_jku()
    layer = (
        Hopfield(
            stored_pattern_as_static=True,
            state_pattern_as_static=True,
            pattern_projection_as_static=True,
            normalize_stored_pattern=False,
            normalize_state_pattern=False,
            normalize_pattern_projection=False,
            normalize_stored_pattern_affine=False,
            normalize_state_pattern_affine=False,
            normalize_pattern_projection_affine=False,
            disable_out_projection=True,
            update_steps_max=int(update_steps_max),
            scaling=float(beta),
        )
        .double()
        .eval()
    )
    n_params = sum(p.numel() for p in layer.parameters())
    if n_params != 0:
        raise RuntimeError(f"Expected static hflayers.Hopfield to have 0 parameters, got {n_params}")
    return layer


def _hflayers_mixture_np(
    xi_np: np.ndarray,
    queries_np: np.ndarray,
    beta: float,
    update_steps_max: int,
    chunk_B: int,
    threads: int,
) -> np.ndarray:
    """Host-side chunked forward pass through the official hflayers.Hopfield layer."""
    torch, _ = _import_jku()
    if threads > 0:
        torch.set_num_threads(int(threads))
    layer = _cached_official_layer(float(beta), int(update_steps_max))
    keys = torch.as_tensor(np.asarray(xi_np, dtype=np.float64))
    q_all = torch.as_tensor(np.asarray(queries_np, dtype=np.float64))
    B = q_all.shape[0]
    outs = []
    with torch.no_grad():
        for start in range(0, B, max(1, int(chunk_B))):
            q = q_all[start : start + int(chunk_B)]
            out = layer((keys.unsqueeze(0), q.unsqueeze(0), keys.unsqueeze(0)))[0]
            outs.append(out.cpu().numpy())
    return np.concatenate(outs, axis=0).astype(queries_np.dtype, copy=False)


# --- Pure-JAX helpers (usable without torch/hflayers) ---


def mixture_closed_form(xi: jax.Array, S: jax.Array, beta: float | jax.Array) -> jax.Array:
    """Closed-form ``X^T softmax(beta X s)`` for parity gate G-J1 and bridge tests."""
    xi_arr = jnp.asarray(xi)
    S2 = jnp.atleast_2d(jnp.asarray(S, dtype=xi_arr.dtype))
    logits = float(beta) * (S2 @ xi_arr.T)
    weights = jax.nn.softmax(logits, axis=-1)
    return weights @ xi_arr


def sign_readout(o: jax.Array, s: jax.Array) -> jax.Array:
    """Sign readout with tie-keep (Decision D1): ``o > 0 -> +1, o < 0 -> -1, o == 0 -> s``."""
    return jnp.where(o > 0.0, 1.0, jnp.where(o < 0.0, -1.0, s)).astype(s.dtype)


def ramsauer_energy(xi: jax.Array, s: jax.Array, beta: float | jax.Array) -> jax.Array:
    """Ramsauer et al. Eq. 2 energy: ``-lse(beta, xi @ s) + 0.5 s.s + beta^-1 ln K + 0.5 M^2``."""
    xi_arr = jnp.asarray(xi)
    s_arr = jnp.asarray(s, dtype=xi_arr.dtype)
    K = xi_arr.shape[0]
    b = jnp.asarray(beta, dtype=xi_arr.dtype)
    lse = jax.scipy.special.logsumexp(b * (xi_arr @ s_arr)) / b
    M_sq = jnp.max(jnp.sum(xi_arr * xi_arr, axis=-1))
    return -lse + 0.5 * jnp.dot(s_arr, s_arr) + (jnp.log(float(K)) / b) + 0.5 * M_sq


def separation(patterns: jax.Array) -> jax.Array:
    """Per-pattern separation ``Delta_i = x_i.x_i - max_{j != i} x_i.x_j`` (Ramsauer Eq. 5)."""
    X = jnp.asarray(patterns)
    K = X.shape[0]
    if K <= 1:
        return jnp.full((K,), jnp.inf, dtype=X.dtype)
    gram = X @ X.T
    self_dots = jnp.diag(gram)
    masked = gram.at[jnp.diag_indices(K)].set(-jnp.inf)
    max_other = jnp.max(masked, axis=-1)
    return self_dots - max_other


def retrieval_error_bound(
    beta: float | jax.Array,
    K: int,
    N: int,
    Delta: float | jax.Array,
    dist_cue: float | jax.Array,
    dist_fp: float | jax.Array = 0.0,
) -> jax.Array:
    """Ramsauer Theorem 5 (Eq. 8) one-step Euclidean retrieval error upper bound."""
    if int(K) <= 1:
        return jnp.asarray(0.0, dtype=jnp.float64)
    M = jnp.sqrt(jnp.asarray(float(N), dtype=jnp.float64))
    max_dist = jnp.maximum(jnp.asarray(dist_cue, dtype=jnp.float64), jnp.asarray(dist_fp, dtype=jnp.float64))
    exponent = -jnp.asarray(beta, dtype=jnp.float64) * (jnp.asarray(Delta, dtype=jnp.float64) - 2.0 * max_dist * M)
    return 2.0 * float(K - 1) * jnp.exp(exponent) * M


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["xi"],
    meta_fields=["beta", "backend", "iterations", "update_steps_max", "chunk_B", "threads", "exp_macs"],
)
@dataclass(frozen=True)
class JKUHopfield:
    """Official JKU ``hflayers.Hopfield`` wrapped as an ``AssociativeMemory`` pytree."""

    xi: jax.Array
    beta: float = 1.0
    backend: str = "hflayers"
    iterations: int = 1
    update_steps_max: int = 0
    chunk_B: int = 256
    threads: int = 2
    exp_macs: float = 8.0

    name: ClassVar[str] = "hopfield_jku"
    family: ClassVar[str] = "exp"
    jittable: ClassVar[bool] = True
    DEFAULT_TEST_CONFIG: ClassVar[dict[str, Any]] = {
        "model": {"name": "hopfield_jku", "backend": "hflayers", "beta": 1.0}
    }

    @property
    def n_units(self) -> int:
        return int(self.xi.shape[1])

    @property
    def n_memories(self) -> int:
        return int(self.xi.shape[0])

    @property
    def n_params(self) -> int:
        return int(self.xi.shape[0] * self.xi.shape[1])

    def cost_per_update(self, K: int) -> float:
        return float(2 * K + K * self.exp_macs / max(1, self.n_units))

    @classmethod
    def fit(cls, patterns: jax.Array, cfg: dict[str, Any]) -> JKUHopfield:
        """Validate ±1 patterns and official ``hflayers`` availability; store ``xi``."""
        _import_jku()
        mcfg = cfg.get("model", {})
        rcfg = cfg.get("run", {})
        ccfg = cfg.get("cost", {})
        beta = float(mcfg.get("beta", 1.0))
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        backend = str(mcfg.get("backend", "hflayers"))
        if backend != "hflayers":
            raise ValueError(f"Only official backend='hflayers' is supported, got {backend!r}")
        xi = jnp.array(patterns, copy=True)
        return cls(
            xi=xi,
            beta=beta,
            backend=backend,
            iterations=int(mcfg.get("iterations", 1)),
            update_steps_max=int(mcfg.get("update_steps_max", 0)),
            chunk_B=int(rcfg.get("chunk_B", 256)),
            threads=int(rcfg.get("threads", 2)),
            exp_macs=float(ccfg.get("exp_macs", 8.0)),
        )

    def mixture(self, S: jax.Array) -> jax.Array:
        """Evaluate official ``hflayers.Hopfield`` mixture ``(B, N)`` via ``jax.pure_callback``."""
        S2 = jnp.atleast_2d(jnp.asarray(S, dtype=self.xi.dtype))
        result_spec = jax.ShapeDtypeStruct(S2.shape, S2.dtype)
        beta = self.beta
        u_steps = self.update_steps_max
        chunk_B = self.chunk_B
        threads = self.threads

        def _cb(xi_host, s_host):
            return _hflayers_mixture_np(xi_host, s_host, beta, u_steps, chunk_B, threads)

        return jax.pure_callback(_cb, result_spec, self.xi, S2, vmap_method="sequential")

    def energy(self, s: jax.Array) -> jax.Array:
        """Compute Ramsauer et al. energy in pure JAX."""
        return ramsauer_energy(self.xi, s, self.beta)

    def recall(
        self,
        cues: jax.Array,
        key: jax.Array,
        *,
        clamp: jax.Array | None = None,
        max_steps: int | None = None,
    ) -> RecallResult:
        """Run ``iterations`` passes of official JKU mixture with sign readout (ties keep)."""
        cues2 = jnp.atleast_2d(jnp.asarray(cues, dtype=self.xi.dtype))
        B = cues2.shape[0]
        n_iters = self.iterations if max_steps is None else max(1, int(max_steps))
        clamp_mask = None if clamp is None else jnp.asarray(clamp, dtype=jnp.bool_)

        cur = cues2
        prev = cues2
        o = cues2
        for _ in range(n_iters):
            prev = cur
            o = self.mixture(cur)
            nxt = sign_readout(o, cur)
            if clamp_mask is not None:
                nxt = jnp.where(clamp_mask[None, :], cues2, nxt)
            cur = nxt

        converged = jnp.all(cur == prev, axis=-1)
        energies = jax.vmap(self.energy)(cur)
        steps = jnp.full((B,), n_iters, dtype=jnp.int32)
        return RecallResult(
            state=cur,
            energy=energies,
            steps=steps,
            converged=converged,
            aux={"mixture": o},
        )

    def is_fixed_point(self, s: jax.Array) -> jax.Array:
        """Return True iff sign readout of official JKU mixture leaves ``s`` unchanged."""
        s_arr = jnp.asarray(s, dtype=self.xi.dtype)
        o = self.mixture(s_arr[None, :])[0]
        return jnp.all(sign_readout(o, s_arr) == s_arr)

    def is_fixed_point_batch(self, S: jax.Array) -> jax.Array:
        """Row-wise ``is_fixed_point`` with ONE host callback (``vmap`` would make one per row)."""
        S2 = jnp.atleast_2d(jnp.asarray(S, dtype=self.xi.dtype))
        o = self.mixture(S2)
        return jnp.all(sign_readout(o, S2) == S2, axis=-1)

    def describe(self) -> dict[str, Any]:
        pkg = jku_package_info()
        return {
            "name": self.name,
            "family": self.family,
            "N": self.n_units,
            "K": self.n_memories,
            "backend": self.backend,
            "beta": self.beta,
            "update_steps_max": self.update_steps_max,
            "iterations": self.iterations,
            "dtype": str(self.xi.dtype),
            **pkg,
        }
