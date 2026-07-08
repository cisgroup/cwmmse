import numpy as np
import pytest

from cwmmse.entropy import coarse_grain, mmse_profile, mv_sample_entropy


def test_coarse_grain_scale_one_is_identity():
    x = np.arange(12, dtype=float).reshape(6, 2)
    assert np.array_equal(coarse_grain(x, 1), x)


def test_coarse_grain_window_mean():
    x = np.array([[0.0], [2.0], [4.0], [6.0]])
    cg = coarse_grain(x, 2)
    assert cg.shape == (2, 1)
    assert np.allclose(cg.ravel(), [1.0, 5.0])


def test_coarse_grain_drops_remainder():
    cg = coarse_grain(np.ones((5, 1)), 2)
    assert cg.shape == (2, 1)


def test_constant_signal_has_zero_entropy():
    x = np.ones((500, 2))
    assert mv_sample_entropy(x, m=(2, 2), tau=(1, 1), r=0.2) == 0.0


def test_entropy_is_nonnegative():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 2))
    assert mv_sample_entropy(x, m=(2, 2), tau=(1, 1), r=0.2) >= 0.0


def test_noise_more_complex_than_smooth_cycle():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 40 * np.pi, 2000)
    cycle = np.column_stack([np.sin(t), np.cos(t)])
    noise = rng.standard_normal((2000, 2))
    e_cycle = mv_sample_entropy(cycle, m=(2, 2), tau=(1, 1), r=0.2)
    e_noise = mv_sample_entropy(noise, m=(2, 2), tau=(1, 1), r=0.2)
    assert e_noise > e_cycle


def test_deterministic_given_input():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((300, 2))
    a = mv_sample_entropy(x, m=(2, 2), tau=(1, 1), r=0.2)
    b = mv_sample_entropy(x, m=(2, 2), tau=(1, 1), r=0.2)
    assert a == b


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        mv_sample_entropy(np.zeros((100, 2)), m=(2, 2, 2), tau=(1, 1, 1), r=0.2)


def test_mmse_profile_shape_and_sign():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2000, 2))
    prof = mmse_profile(x, m=(2, 2), tau=(1, 1), r=0.2, scales=range(1, 6))
    assert prof.shape == (5,)
    assert np.all(prof >= 0.0)
