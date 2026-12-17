"""Use a shared normal factor for common-mode error and independent residuals for level-specific error. The same energy draws are used at every temperature. Report central 95% simulation intervals conditional on the supplied uncertainty model."""

import numpy as np

from .model import arrays, distribution


def audit(data, result):
    e, g, a, temps = arrays(data)
    sigma = np.asarray(data["sigma"], float)
    rho = float(data.get("correlation", 0))
    n = data.get("draws", 2000)
    if (
        sigma.shape != e.shape
        or np.any(sigma < 0)
        or not np.isfinite(sigma).all()
        or not 0 <= rho <= 1
    ):
        raise ValueError("invalid sigma or correlation")
    if type(n) != int or not 2 <= n <= 100000 or n * len(e) > 10000000:
        raise ValueError("draw count outside simulation budget")
    rng = np.random.default_rng(data.get("seed", 0))
    z = np.sqrt(rho) * rng.normal(size=(n, 1)) + np.sqrt(1 - rho) * rng.normal(
        size=(n, len(e))
    )
    draws = e + sigma * z

    def interval(x):
        return np.quantile(x, [0.025, 0.5, 0.975], axis=0).tolist()

    rows = []
    for t in temps:
        p, _ = distribution(draws, g, t)
        rows.append(
            {"kelvin": float(t), "signal": interval(p @ a), "population": interval(p)}
        )
    return {"quantiles": [0.025, 0.5, 0.975], "temperatures": rows}
