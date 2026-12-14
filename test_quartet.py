import numpy as np
import pytest

from quartet.evaluate import compare
from quartet.relief import project


def test_depth_is_not_brightness():
    assert project(17.0, 4.0, 0.0, 45.0, 8.0) == (17.0, 4.0)
    p = np.array(project(0.0, 0.0, -30.0, 32.5, 0.0))
    assert 2 * p[0] == pytest.approx(3.482142857)
    assert p[1] == 0
    q = np.array(project(0.0, 0.0, -30.0, 0.0, -32.5))
    assert q[0] == 0 and q[1] == -p[0]


def test_holdout_does_not_fit_baseline_to_test_views():
    values = {
        "target": np.array([[1.0], [0.0], [1.0], [0.0]]),
        "replay": np.zeros((4, 1)),
        "train": np.array([True, False, True, False]),
        "coverage": np.ones((4, 1), bool),
    }
    r = compare(values)
    assert r["constant_rmse"] == 1 and r["binary_rmse"] == 0 and r["held_views"] == 2
    values["train"][:] = True
    with pytest.raises(ValueError):
        compare(values)
