import numpy as np

from ensemblethermo.experiment import experiment, gradient
from ensemblethermo.model import distribution


def test_gradient_matches_perturbation():
    e = np.array([0.0, 1.0])
    g = np.array([2.0, 1.0])
    obs = np.array([3.0, 1.0])
    for direction in np.eye(2):
        a, b = [distribution(e + h * direction, g, 300)[0] @ obs for h in [1e-5, -1e-5]]
        assert np.isclose((a - b) / 2e-5, gradient(e, g, obs, 300) @ direction)


def test_small_noise():
    r = experiment()[0]
    assert abs(r["linear_sd"] / r["simulated_sd"] - 1) < 0.025
