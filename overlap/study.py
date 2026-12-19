"""Known-answer harmonic ensembles with adjustable temporal dependence."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import lfilter

from .solver import fit
from .uncertainty import bootstrap, contrast


@dataclass(frozen=True)
class Spring:
    center: float
    stiffness: float
    offset: float = 0.0

    def __post_init__(self):
        if (
            not np.isfinite([self.center, self.stiffness, self.offset]).all()
            or self.stiffness <= 0
        ):
            raise ValueError("Invalid harmonic parameters")

    @property
    def free_energy(self):
        return float(self.offset + 0.5 * np.log(self.stiffness / (2 * np.pi)))

    def potential(self, x):
        return self.offset + 0.5 * self.stiffness * (x - self.center) ** 2

    def trajectory(self, n, rho, rng):
        """Draw an AR(1) chain initialized exactly at its stationary marginal."""
        if abs(rho) >= 1 or not np.isfinite(rho) or n < 1:
            raise ValueError("Need a stationary chain and positive sample size")
        innovations = rng.normal(size=n)
        innovations[1:] *= np.sqrt(1 - rho * rho)
        positions = lfilter([1.0], [1.0, -rho], innovations)
        return self.center + positions / np.sqrt(self.stiffness)


STATES = (
    Spring(-1.5, 1.0),
    Spring(-0.5, 1.5, 0.3),
    Spring(0.5, 0.8, -0.4),
    Spring(1.5, 2.0, 0.45),
)
TARGET = Spring(0.2, 1.3, 0.15)
DIRECTION = (-1.0, 0.0, 0.0, 1.0)


def generate(n, rho, rng):
    x = np.concatenate([s.trajectory(n, rho, rng) for s in STATES])
    u = np.array([s.potential(x) for s in STATES])
    return x, u, [n] * len(STATES)


def example(seed=712):
    x, u, n = generate(1024, 0.9, np.random.default_rng(seed))
    result = fit(u, n)
    projected = result.reweight(TARGET.potential(x))
    draws = bootstrap(u, n, block=64, repetitions=200, seed=seed + 1)
    errors = draws[:, -1] - draws[:, 0]
    return {
        "seed": seed,
        "sampled_states": [asdict(s) for s in STATES],
        "fit": result.report(),
        "target": {
            "parameters": asdict(TARGET),
            "exact_free_energy": TARGET.free_energy - STATES[0].free_energy,
            "estimated_free_energy": projected.relative_free_energy,
            "estimated_mean_position": projected.expectation(x),
            "effective_frames": projected.effective_frames,
        },
        "contrast_by_block": {
            str(block): asdict(contrast(result, DIRECTION, block=block))
            for block in (1, 4, 16, 32, 64, 128)
        },
        "bootstrap": {
            "block": 64,
            "replications": len(draws),
            "standard_error": float(errors.std(ddof=1)),
            "percentile_interval": np.quantile(errors, [0.025, 0.975]).tolist(),
        },
    }


def calibration(seed=712, repetitions=160):
    """Compare nominal 95 percent intervals at fixed sample count."""
    if type(repetitions) is not int or repetitions < 2:
        raise ValueError("Need at least two calibration replications")
    truth = STATES[-1].free_energy - STATES[0].free_energy
    blocks = (1, 16, 64)
    conditions = []
    for rho in (0.0, 0.9):
        # Common random numbers pair corresponding runs across conditions.
        rng = np.random.default_rng(seed)
        estimates = []
        gaps = []
        records = {b: [] for b in blocks}
        for _ in range(repetitions):
            _, u, n = generate(1024, rho, rng)
            result = fit(u, n)
            estimates.append(result.f[-1])
            gaps.append(result.gap)
            for block in blocks:
                records[block].append(contrast(result, DIRECTION, block=block))
        empirical = float(np.std(estimates, ddof=1))
        diagnostics = []
        for block, rows in records.items():
            covered = sum(row.interval[0] <= truth <= row.interval[1] for row in rows)
            rate = covered / repetitions
            mean_se = float(np.mean([row.standard_error for row in rows]))
            diagnostics.append(
                {
                    "block": block,
                    "mean_standard_error": mean_se,
                    "se_to_empirical_sd": mean_se / empirical,
                    "covered": covered,
                    "coverage": rate,
                    "coverage_mcse": float(np.sqrt(rate * (1 - rate) / repetitions)),
                }
            )
        conditions.append(
            {
                "rho": rho,
                "mean_error": float(np.mean(estimates) - truth),
                "empirical_sd": empirical,
                "mean_gap": float(np.mean(gaps)),
                "intervals": diagnostics,
            }
        )
    return {
        "true_endpoint_difference": truth,
        "replications_per_condition": repetitions,
        "seed": seed,
        "frames_per_state": 1024,
        "conditions": conditions,
    }
