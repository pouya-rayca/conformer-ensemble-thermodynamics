"""Check stratification, temporal dependence and calibrated examples."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from overlap import batch_covariance, bootstrap, contrast, fit
from overlap.__main__ import main
from overlap.study import STATES, TARGET, generate
from overlap.uncertainty import circular_indices


def test_stratified_scalar_variance():
    reduced = np.random.default_rng(3).normal(size=(2, 60))
    fitted = fit(reduced, [20, 40])
    p, q = fitted.probabilities
    variance = (20 * q[:20].var(ddof=1) + 40 * q[20:].var(ddof=1)) / (p @ q) ** 2
    estimate = contrast(fitted, [-1, 1], block=1)
    assert estimate.standard_error**2 == pytest.approx(variance)


def test_identical_distributions_with_constants():
    result = fit([np.arange(12), np.arange(12) + 8], [6, 6])
    assert result.gap == pytest.approx(1)
    assert contrast(result, [-1, 1], block=2).interval == pytest.approx([8, 8])


def test_batch_covariance_is_anchored_psd():
    _, u, n = generate(128, 0.7, np.random.default_rng(7))
    cov = batch_covariance(fit(u, n), 8)
    np.testing.assert_array_equal(cov[0], np.zeros(4))
    np.testing.assert_allclose(cov, cov.T)
    assert np.min(np.linalg.eigvalsh(cov[1:, 1:])) > 0


def test_circular_blocks_stay_in_source_and_preserve_order():
    indices = circular_indices([11, 17], 4, np.random.default_rng(13))
    assert len(indices) == 28
    for start, length in [(0, 11), (11, 17)]:
        local = indices[start : start + length] - start
        assert np.all((0 <= local) & (local < length))
        for i in range(0, length, 4):
            assert np.all(np.diff(local[i : i + 4]) % length == 1)


def test_bootstrap_refits_exact_indices():
    _, u, n = generate(30, 0.6, np.random.default_rng(1))
    actual = bootstrap(u, n, block=4, repetitions=6, seed=5)
    rng = np.random.default_rng(5)
    for draw in actual:
        indices = circular_indices(n, 4, rng)
        np.testing.assert_allclose(draw, fit(u[:, indices], n).f)
    assert actual[:, -1].std() > 0


@pytest.mark.parametrize("block", [0, 2.0, 5, 12])
def test_bad_block_sizes(block):
    result = fit(np.ones((2, 24)), [12, 12])
    with pytest.raises(ValueError):
        batch_covariance(result, block)


def test_harmonic_marginals_against_quadrature():
    x, u, n = generate(4096, 0, np.random.default_rng(9))
    result = fit(u, n)

    def energy(spring):
        z, _ = quad(lambda point: np.exp(-spring.potential(point)), -np.inf, np.inf)
        return -np.log(z)

    expected = np.array([energy(s) for s in STATES]) - energy(STATES[0])
    np.testing.assert_allclose(result.f, expected, atol=0.075)
    target = result.reweight(TARGET.potential(x))
    assert target.relative_free_energy == pytest.approx(
        energy(TARGET) - energy(STATES[0]), abs=0.05
    )
    assert target.expectation(x) == pytest.approx(TARGET.center, abs=0.05)


def test_cli_symmetric_fixture(monkeypatch, capsys):
    path = Path(__file__).parents[1] / "fixture.json"
    monkeypatch.setattr(sys, "argv", ["overlap", "fit", str(path), "--block", "2"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["last_minus_first"]["value"] == pytest.approx(0)
    assert report["target_mean"] == pytest.approx(0)
    assert report["spectral_gap"] == pytest.approx(0.84178359561)
