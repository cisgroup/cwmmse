import numpy as np

from cwmmse.aggregate import cwmmse as cwmmse_agg
from cwmmse.weighting import ensemble_functionals


def test_single_cluster():
    f = ensemble_functionals(np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4, dtype=int))
    assert f["cluster_entropy"] == 0.0
    assert f["cwmmse"] == 0.0
    assert f["cwmmse_normalized"] == 0.0
    assert np.isclose(f["mean_mmse"], 2.5)


def test_two_equal_clusters_uniform_complexity():
    f = ensemble_functionals(np.ones(4), np.array([0, 0, 1, 1]))
    assert np.isclose(f["mean_mmse"], 1.0)
    assert np.isclose(f["cluster_entropy"], np.log(2))
    assert np.isclose(f["cwmmse"], np.log(2))
    assert np.isclose(f["cwmmse_normalized"], 1.0)


def test_cwmmse_matches_aggregate():
    rng = np.random.default_rng(0)
    e = rng.random(50)
    labels = rng.integers(0, 6, size=50)
    assert np.isclose(ensemble_functionals(e, labels)["cwmmse"], cwmmse_agg(e, labels))


def test_mean_and_diversity_disagree_but_cwmmse_balances():
    e_simple = np.full(10, 0.5)
    lab_simple = np.arange(10)
    e_complex = np.full(10, 2.0)
    lab_complex = np.repeat([0, 1], 5)
    a = ensemble_functionals(e_simple, lab_simple)
    b = ensemble_functionals(e_complex, lab_complex)
    assert a["mean_mmse"] < b["mean_mmse"]
    assert a["cluster_entropy"] > b["cluster_entropy"]
    assert a["cwmmse"] > 0 and b["cwmmse"] > 0
