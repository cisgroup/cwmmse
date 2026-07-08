import numpy as np

from cwmmse.seismic import window_segments


def test_window_segments_shape_count_and_times():
    sr = 20.0
    n = 20 * 60 * 5
    data = np.random.default_rng(0).standard_normal((n, 3))
    window_samples = int(60 * sr)
    segs, times = window_segments(data, window_samples, sr, origin_offset_s=60.0)
    assert len(segs) == 5
    assert segs[0].shape == (window_samples, 3)
    assert np.isclose(times[0], -60.0)
    assert np.isclose(times[1], 0.0)
