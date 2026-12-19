"""Dense multistate Bennett acceptance ratio estimation from pooled frames."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp

FloatArray = NDArray[np.float64]


class OverlapError(ValueError):
    """The data cannot resolve relative normalizations to numerical precision."""


@dataclass(frozen=True)
class Reweighted:
    """An unsampled target, with normalized expectation weights on pooled frames."""

    relative_free_energy: float
    weights: FloatArray = field(repr=False)

    @property
    def effective_frames(self) -> float:
        """Kish count from weight concentration, ignoring time correlation."""
        return float(1 / (self.weights @ self.weights))

    def expectation(self, values: ArrayLike) -> float:
        observable = np.asarray(values, dtype=float)
        if observable.shape != self.weights.shape or not np.isfinite(observable).all():
            raise ValueError("Supply one finite observable per frame")
        return float(self.weights @ observable)


@dataclass(frozen=True)
class Fit:
    """The first state's free energy is fixed at zero throughout."""

    f: FloatArray
    counts: NDArray[np.int64]
    iterations: int
    residual: float
    overlap: FloatArray
    gap: float
    probabilities: FloatArray = field(repr=False)
    reference: FloatArray = field(repr=False)
    log_denominator: FloatArray = field(repr=False)

    @property
    def weights(self) -> FloatArray:
        """Row i contains the expectation weights for sampled state i."""
        return self.probabilities / self.counts[:, None]

    def reweight(self, potential: ArrayLike) -> Reweighted:
        """Estimate one target with no observations of its own."""
        u = np.asarray(potential, dtype=float)
        if u.shape != self.reference.shape or not np.isfinite(u).all():
            raise ValueError("Need one finite target potential per frame")
        log_mass = -(u - self.reference) - self.log_denominator
        normalizer = logsumexp(log_mass)
        if not np.isfinite(normalizer):
            raise OverlapError("Target normalization is nonfinite")
        return Reweighted(float(-normalizer), np.exp(log_mass - normalizer))

    def report(self) -> dict:
        return {
            "relative_free_energies": self.f.tolist(),
            "counts": self.counts.tolist(),
            "iterations": self.iterations,
            "maximum_relative_score_error": self.residual,
            "overlap": self.overlap.tolist(),
            "spectral_gap": self.gap,
            "weight_effective_frames": (1 / np.sum(self.weights**2, axis=1)).tolist(),
        }


def _inputs(reduced: ArrayLike, counts: ArrayLike):
    u = np.array(reduced, dtype=float, copy=True)
    n = np.asarray(counts)
    if n.ndim != 1 or len(n) < 2 or n.dtype.kind not in "iu" or np.any(n <= 0):
        raise ValueError(
            "Need at least two sampled states with positive integer counts"
        )
    if u.shape != (len(n), sum(int(v) for v in n)):
        raise ValueError("Potential matrix must have shape (states, sum(counts))")
    if not np.isfinite(u).all():
        raise ValueError("All reduced potentials must be finite")
    return u, n.astype(np.int64)


def information(probabilities: FloatArray) -> FloatArray:
    """Construct the score Jacobian as a weighted graph Laplacian.

    Summing the off-diagonal weights avoids cancellation for nearly isolated
    states whose own probability is close to one on their source frames.
    """
    gram = probabilities @ probabilities.T
    np.fill_diagonal(gram, 0)
    return np.diag(gram.sum(axis=1)) - gram


def fit(
    reduced: ArrayLike,
    counts: ArrayLike,
    *,
    tolerance: float = 1e-11,
    max_steps: int = 150,
    min_gap: float = 1e-9,
) -> Fit:
    """Fit sampled states by damped Newton steps on the conditional log loss.

    Frames must be grouped by source state and ordered chronologically within
    each state if a subsequent uncertainty calculation uses consecutive blocks.
    """
    u, n = _inputs(reduced, counts)
    if not 0 < tolerance < 1 or not 0 <= min_gap < 1:
        raise ValueError("Invalid convergence or overlap threshold")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    # Common frame offsets cancel from every conditional probability. Row
    # offsets absorb energy-zero differences and are restored in the output.
    reference = u.min(axis=0)
    u -= reference
    offsets = u.min(axis=1)
    u -= offsets[:, None]
    logits = np.log(n)[:, None] - u
    x = np.zeros(len(n))

    def evaluate(theta):
        current = logits + theta[:, None]
        log_d = logsumexp(current, axis=0)
        probabilities = np.exp(current - log_d)
        gradient = probabilities.sum(axis=1) - n
        return float(log_d.sum() - theta @ n), probabilities, gradient, log_d

    value, p, gradient, log_d = evaluate(x)
    for step in range(max_steps + 1):
        residual = float(np.max(np.abs(gradient) / n))
        if residual <= tolerance:
            break
        if step == max_steps:
            raise OverlapError(f"Unconverged score after {step} updates")
        try:
            direction = np.linalg.solve(information(p)[1:, 1:], -gradient[1:])
        except np.linalg.LinAlgError as error:
            raise OverlapError(
                "Singular score Jacobian. Check state overlap"
            ) from error
        slope = gradient[1:] @ direction
        if not np.isfinite(direction).all() or slope >= 0:
            raise OverlapError("No descent direction for the gauge-fixed solve")
        # A tiny Hessian can yield extreme proposals. Bound the total change
        # and halve as needed to respect sufficient decrease.
        scale = min(1.0, 40.0 / np.max(np.abs(direction)))
        for _ in range(50):
            trial = x.copy()
            trial[1:] += scale * direction
            updated, q, grad, denom = evaluate(trial)
            slack = 8 * np.finfo(float).eps * max(abs(value), 1.0)
            if updated <= value + 1e-4 * scale * slope + slack:
                x, value, p, gradient, log_d = trial, updated, q, grad, denom
                break
            scale *= 0.5
        else:
            raise OverlapError("Line search failed, inspect the potential matrix")

    # The stochastic overlap has the same spectrum as this symmetric matrix.
    gram = p @ p.T
    scale = np.sqrt(n)
    spectrum = np.linalg.eigvalsh(gram / np.outer(scale, scale))
    gap = float(1 - spectrum[-2])
    if gap <= max(min_gap, 10 * tolerance):
        raise OverlapError(f"Unresolved state separation, overlap gap {gap:.4g}")
    f = x + offsets - offsets[0]
    return Fit(
        f, n, step, residual, gram / n[:, None], gap, p, reference, log_d - offsets[0]
    )
