import numpy as np
import pytest

from cwmmse.aggregate import cluster_proportions, cwmmse, tscsi


def test_single_cluster_is_zero():
    assert cwmmse(np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4, dtype=int)) == 0.0


def test_two_equal_clusters_known_value():
    e = np.ones(4)
    labels = np.array([0, 0, 1, 1])
    assert np.isclose(cwmmse(e, labels), np.log(2))


def test_profile_input_returns_per_scale_vector():
    e = np.tile(np.array([1.0, 2.0]), (4, 1))
    labels = np.array([0, 0, 1, 1])
    out = cwmmse(e, labels)
    assert out.shape == (2,)
    assert np.allclose(out, [np.log(2), 2 * np.log(2)])


def test_cluster_proportions_sum_to_one():
    p = cluster_proportions(np.array([0, 0, 1, 2, 2, 2]))
    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(sorted(p), [1 / 6, 2 / 6, 3 / 6])


def test_tscsi_bounds():
    assert tscsi(np.ones(10, dtype=int)) == 0.0
    assert np.isclose(tscsi(np.arange(10)), 1.0)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        cwmmse(np.array([1.0, 2.0]), np.array([0, 1, 2]))
