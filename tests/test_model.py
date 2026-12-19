import numpy as np
import pytest

from ensemblethermo.model import R, analyze


def study(t=300, **changes):
    d = {
        "energy": [0, 1],
        "degeneracy": [1, 2],
        "temperature": [t],
        "observable": [1, 2],
    }
    return analyze(d | changes)["levels"][0]


def test_response():
    r = study()
    slope = (study(300.01)["signal"] - study(299.99)["signal"]) / 0.02
    assert slope == pytest.approx(r["slope"])
    assert r["free_energy"] == pytest.approx(r["mean_energy"] - 300 * r["entropy"])


def test_equal_levels():
    r = study(energy=[3, 3])
    assert r["effective_microstates"] == pytest.approx(3)
    assert r["entropy"] == pytest.approx(R * np.log(3))
    assert r["heat_capacity"] == 0


def test_freezing():
    assert study(0.001, energy=[-5000, 800])["population"] == [1, 0]


@pytest.mark.parametrize(
    "change",
    [
        {"degeneracy": [1, 0.5]},
        {"energy": [0]},
        {"temperature": [0]},
        {"observable": [1, np.nan]},
    ],
)
def test_bad_input(change):
    with pytest.raises(ValueError):
        study(**change)
