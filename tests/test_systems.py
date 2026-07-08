import numpy as np
import pytest

from cwmmse.systems import lorenz, rossler, simulate_ensemble


def test_lorenz_fixed_point_at_origin():
    assert lorenz([0.0, 0.0, 0.0], 0.0) == [0.0, 0.0, 0.0]


def test_rossler_returns_three_components():
    assert len(rossler([1.0, 1.0, 1.0], 0.0)) == 3


def test_simulate_ensemble_shape():
    traj = simulate_ensemble("lorenz", {"rho": 28}, n_traj=3, n_points=500,
                             keep_last=200, seed=0)
    assert traj.shape == (3, 200, 3)


def test_simulate_ensemble_reproducible_with_seed():
    kw = dict(n_traj=2, n_points=400, keep_last=100)
    a = simulate_ensemble("rossler", {}, seed=7, **kw)
    b = simulate_ensemble("rossler", {}, seed=7, **kw)
    assert np.array_equal(a, b)


def test_simulate_ensemble_seed_changes_output():
    kw = dict(n_traj=2, n_points=400, keep_last=100)
    a = simulate_ensemble("rossler", {}, seed=1, **kw)
    b = simulate_ensemble("rossler", {}, seed=2, **kw)
    assert not np.array_equal(a, b)


def test_unknown_system_raises():
    with pytest.raises(ValueError):
        simulate_ensemble("henon", {}, n_traj=1)
