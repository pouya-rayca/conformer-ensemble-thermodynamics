"""Canonical statistics for grouped discrete states."""

import numpy as np
from scipy.special import logsumexp

R = 0.00198720425864083


def arrays(data):
    e, g, a, t = [
        np.array(data[k], dtype=float)
        for k in ("energy", "degeneracy", "observable", "temperature")
    ]
    if any(v.ndim != 1 or not v.size or not np.isfinite(v).all() for v in (e, g, a, t)):
        raise ValueError("expected finite nonempty vectors")
    if not e.shape == a.shape == g.shape:
        raise ValueError("level vectors must have equal length")
    if np.any(g < 1) or np.any(g != np.floor(g)) or np.any(t <= 0):
        raise ValueError("bad multiplicity or temperature")
    return e, g, a, t


def distribution(e, g, t):
    """Vectorized over any leading Monte Carlo dimensions."""
    minimum = e.min(axis=-1, keepdims=True)
    logw = np.log(g) - (e - minimum) / (R * t)
    partition = logsumexp(logw, axis=-1, keepdims=True)
    return np.exp(logw - partition), (minimum - R * t * partition).squeeze(axis=-1)


def summarize(e, g, a, t):
    p, f = distribution(e, g, t)
    u = p @ e
    centered = e - u
    entropy = -R * (p[p > 0] @ np.log(p[p > 0] / g[p > 0]))
    return {
        "kelvin": float(t),
        "population": p.tolist(),
        "mean_energy": float(u),
        "free_energy": float(f),
        "entropy": float(entropy),
        "effective_microstates": float(np.exp(entropy / R)),
        "heat_capacity": float(p @ centered**2 / (R * t * t)),
        "signal": float(p @ a),
        "slope": float(p @ (centered * (a - p @ a)) / (R * t * t)),
    }


def analyze(data):
    e, g, a, temperatures = arrays(data)
    return {"levels": [summarize(e, g, a, t) for t in temperatures]}
