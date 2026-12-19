import numpy as np
import pytest

from ensemblethermo.audit import audit
from ensemblethermo.model import analyze


@pytest.mark.parametrize("s,rho", [(1, 1), (0, 0)])
def test_no_relative_error(s, rho):
    d = {
        "energy": [0, 0.5],
        "degeneracy": [2, 3],
        "observable": [1, 4],
        "temperature": [300],
        "sigma": [s, s],
        "correlation": rho,
    }
    r = analyze(d)
    assert np.allclose(
        audit(d, r)["temperatures"][0]["population"], r["levels"][0]["population"]
    )


def test_negative_error():
    d = {
        "energy": [0],
        "degeneracy": [1],
        "observable": [1],
        "temperature": [300],
        "sigma": [-1],
    }
    with pytest.raises(ValueError):
        audit(d, analyze(d))
