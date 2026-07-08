import numpy as np
import pytest

from cwmmse.analysis import ensemble_cwmmse


def test_identical_segments_single_cluster_zero_cwmmse():
    ramp = np.linspace(0, 1, 20)
    seg = np.repeat(np.column_stack([ramp, ramp])[None], 5, axis=0)
    out = ensemble_cwmmse(seg)
    assert out["k"] == 1
    assert out["cwmmse"] == 0.0


def test_two_separated_groups_positive_cwmmse():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (5, 30, 2))
    b = rng.normal(0, 1, (5, 30, 2)) + 50.0
    out = ensemble_cwmmse(np.concatenate([a, b]), r=0.5)
    assert out["k"] >= 2
    assert out["cwmmse"] > 0.0


def test_requires_at_least_two_segments():
    with pytest.raises(ValueError):
        ensemble_cwmmse(np.zeros((1, 10, 2)))
