"""Known normalizers, independent two-state roots and invariants."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit, softmax

from overlap import OverlapError, fit
from overlap.solver import information


def test_two_point_space_known_normalizations():
    # Observed frequencies in both sources match their exact probabilities.
    labels = np.array([0, 0, 1, 1, 1, 0, 1, 1, 1, 1])
    reduced = -np.log([[0.08, 0.12], [0.2, 0.8]])[:, labels]
    result = fit(reduced, [5, 5])
    assert result.f[1] == pytest.approx(-np.log(5))
    target = result.reweight(-np.log([0.3, 0.7])[labels])
    assert target.relative_free_energy == pytest.approx(-np.log(5))
    assert target.expectation(labels) == pytest.approx(0.7)
    assert 1 <= target.effective_frames <= 10


def test_scalar_bennett_equation():
    a, b = 17, 55
    u, v = np.random.default_rng(42).normal(size=(2, a + b))

    def score(df):
        return expit(np.log(b / a) + df + u - v).sum() - b

    reference = brentq(score, -100, 100)
    assert fit([u, v], [a, b]).f[1] == pytest.approx(reference, abs=1e-10)


def test_offsets_and_permutations_preserve_contrasts():
    rng = np.random.default_rng(3)
    u = rng.normal(size=(3, 24))
    n = np.array([5, 12, 7])
    order = [2, 0, 1]
    result = fit(u, n)
    alt = fit(u[order], n[order])
    np.testing.assert_allclose(alt.f, result.f[order] - result.f[2], atol=1e-10)
    shifts = np.array([10000.0, -12000.0, -100.0])
    transformed = u + shifts[:, None] + rng.normal(0, 2000, size=24)
    moved = fit(transformed, n)
    np.testing.assert_allclose(
        moved.f, result.f + shifts - shifts[0], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(moved.overlap, result.overlap, atol=1e-10)
    for i, potential in enumerate(transformed):
        target = moved.reweight(potential)
        np.testing.assert_allclose(target.weights, result.weights[i], atol=1e-10)
        assert target.relative_free_energy == pytest.approx(moved.f[i], abs=1e-9)
    np.testing.assert_allclose(result.overlap.sum(axis=1), 1)
    flow = n[:, None] * result.overlap
    np.testing.assert_allclose(flow, flow.T)


def test_information_matches_numerical_score_derivative():
    logits = np.random.default_rng(99).normal(size=(4, 40))

    def gradient(delta):
        return softmax(logits + delta[:, None], axis=0).sum(axis=1)

    eps = 1e-5
    finite = np.array(
        [(gradient(v) - gradient(-v)) / (2 * eps) for v in eps * np.eye(4)]
    )
    np.testing.assert_allclose(information(softmax(logits, axis=0)), finite, atol=1e-9)


def test_disjoint_support_fails_even_at_zero_score():
    with pytest.raises(OverlapError, match="gap"):
        fit([[0, 0, 1000, 1000], [1000, 1000, 0, 0]], [2, 2])


@pytest.mark.parametrize("counts", [[1, 0], [1.0, 1.0], [1, 2], [2], [-1, 3]])
def test_bad_counts(counts):
    with pytest.raises(ValueError):
        fit(np.ones((2, 2)), counts)


def test_nonfinite_inputs():
    with pytest.raises(ValueError):
        fit([[0, np.inf], [1, 2]], [1, 1])
    result = fit([[0, 0], [0, 0]], [1, 1])
    with pytest.raises(ValueError):
        result.reweight([np.nan, 1])
    with pytest.raises(ValueError):
        result.reweight([0, 1]).expectation([0])
