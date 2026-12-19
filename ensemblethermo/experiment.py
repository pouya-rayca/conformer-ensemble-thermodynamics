"""Measure when first-order uncertainty propagation breaks down."""

import json

import numpy as np

from .model import R, distribution


def gradient(e, g, signal, t):
    p, _ = distribution(e, g, t)
    return -p * (signal - p @ signal) / (R * t)


def experiment():
    e = np.array([0.0, 0.5, 1.3])
    g = np.array([1.0, 2.0, 4.0])
    signal = np.array([-1.0, 0.5, 2.0])
    t = 298.15
    grad = gradient(e, g, signal, t)
    base = distribution(e, g, t)[0] @ signal
    noise = np.random.default_rng(42).standard_normal((30000, len(e)))
    rows = []
    for scale in [0.01, 0.2, 1.0]:
        p, _ = distribution(e + scale * noise, g, t)
        obs = p @ signal
        rows.append(
            {
                "sigma": scale,
                "linear_sd": float(scale * np.linalg.norm(grad)),
                "simulated_sd": float(obs.std(ddof=1)),
                "mean_shift": float(obs.mean() - base),
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True, allow_nan=False, indent=2))
