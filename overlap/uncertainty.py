"""Stratified uncertainty calculations retaining time order within each state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from .solver import Fit, FloatArray, _inputs, fit, information


def _segments(counts):
    start = 0
    for length in counts:
        yield slice(start, start + int(length))
        start += int(length)


@dataclass(frozen=True)
class Estimate:
    value: float
    standard_error: float
    interval: tuple[float, float]


def contrast(
    result: Fit, coefficients: ArrayLike, *, block: int, level: float = 0.95
) -> Estimate:
    """Normal interval from a stratified batch-means sandwich covariance."""
    c = np.asarray(coefficients, dtype=float)
    if (
        c.shape != result.f.shape
        or not np.isfinite(c).all()
        or not np.isclose(c.sum(), 0, atol=1e-12)
    ):
        raise ValueError(
            "A contrast needs one finite coefficient per state summing to zero"
        )
    if not 0 < level < 1:
        raise ValueError("Interval level must lie strictly between zero and one")
    covariance = batch_covariance(result, block)
    estimate = float(c @ result.f)
    se = float(np.sqrt(max(0.0, c @ covariance @ c)))
    radius = float(norm.isf((1 - level) / 2) * se)
    return Estimate(estimate, se, (estimate - radius, estimate + radius))


def batch_covariance(result: Fit, block: int) -> FloatArray:
    """Estimate free-energy covariance using independent trajectory strata.

    Blocks never cross a trajectory boundary. Require exact divisibility so no
    data are silently excluded when changing the block length.
    """
    counts = result.counts
    if (
        type(block) is not int
        or block <= 0
        or np.any(counts % block)
        or np.any(counts // block < 2)
    ):
        raise ValueError(
            "Choose a positive divisor producing at least two blocks per state"
        )
    p = result.probabilities
    jacobian = information(p)[1:, 1:]
    total = np.zeros_like(jacobian)
    for segment in _segments(counts):
        scores = p[1:, segment].reshape(len(counts) - 1, -1, block).sum(axis=2)
        centered = scores - scores.mean(axis=1, keepdims=True)
        blocks = scores.shape[1]
        total += (blocks / (blocks - 1)) * (centered @ centered.T)
    left = np.linalg.solve(jacobian, total)
    submatrix = np.linalg.solve(jacobian, left.T)
    return np.pad((submatrix + submatrix.T) / 2, ((1, 0), (1, 0)))


def circular_indices(counts: ArrayLike, block: int, rng: np.random.Generator):
    """Sample aligned frame indices from independently wrapped source trajectories."""
    n = np.asarray(counts)
    if n.ndim != 1 or not n.size or n.dtype.kind not in "iu":
        raise ValueError("Expected integer trajectory lengths")
    if type(block) is not int or block < 1 or np.any(n < 2 * block):
        raise ValueError("Need at least two blocks per trajectory")
    parts = []
    for sl in _segments(n):
        size = sl.stop - sl.start
        starts = rng.integers(0, size, size=(size + block - 1) // block)
        local = (starts[:, None] + np.arange(block)) % size
        parts.append(sl.start + local.ravel()[:size])
    return np.concatenate(parts)


def bootstrap(
    reduced: ArrayLike, counts: ArrayLike, *, block: int, repetitions: int, seed: int
) -> FloatArray:
    """Return full refits under circular resampling, failing on any unresolved fit."""
    u, n = _inputs(reduced, counts)
    if type(repetitions) is not int or repetitions < 2:
        raise ValueError("Need at least two bootstrap replications")
    rng = np.random.default_rng(seed)
    draws = np.empty((repetitions, len(n)))
    for i in range(repetitions):
        indices = circular_indices(n, block, rng)
        draws[i] = fit(u[:, indices], n).f
    return draws
