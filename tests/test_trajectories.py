import numpy as np
import pandas as pd

from cwmmse.trajectories import (
    ensemble_velocity_segments,
    local_velocity,
    velocity_windows,
)


def test_local_velocity_eastward_at_equator():
    vx, vy, dt = local_velocity([0.0, 0.0], [0.0, 1.0], [0.0, 3600.0])
    assert np.isclose(vx[0], 111_195 / 3600, rtol=0.01)
    assert abs(vy[0]) < 1e-6
    assert dt[0] == 3600.0


def test_local_velocity_northward():
    vx, vy, _ = local_velocity([0.0, 1.0], [0.0, 0.0], [0.0, 3600.0])
    assert abs(vx[0]) < 1e-6
    assert np.isclose(vy[0], 111_195 / 3600, rtol=0.01)


def test_velocity_windows_regular_count_and_shape():
    n = 25
    segs = velocity_windows(np.arange(n) * 3600.0, np.zeros(n), np.linspace(0, 0.24, n),
                            window=12, dt_nominal=3600)
    assert len(segs) == 2
    assert segs[0].shape == (12, 2)


def test_velocity_windows_rejects_gap():
    t = np.concatenate([np.arange(7) * 3600.0, [7 * 3600 + 1e6],
                        (7 * 3600 + 1e6) + np.arange(1, 9) * 3600.0])
    n = len(t)
    segs = velocity_windows(t, np.zeros(n), np.linspace(0, 0.1, n), window=6, dt_nominal=3600)
    assert all(s.shape == (6, 2) for s in segs)


def test_min_speed_filter_drops_stationary():
    n = 13
    segs = velocity_windows(np.arange(n) * 3600.0, np.zeros(n), np.zeros(n),
                            window=6, dt_nominal=3600, min_speed=1.0)
    assert segs == []


def test_ensemble_velocity_segments_groups_by_id():
    n = 13
    frames = []
    for ind in ("a", "b"):
        frames.append(pd.DataFrame({"id": ind, "t": np.arange(n) * 3600.0,
                                    "lat": 0.0, "lon": 0.01 * np.arange(n)}))
    df = pd.concat(frames, ignore_index=True)
    segs = ensemble_velocity_segments(df, "id", "t", "lat", "lon", window=6, dt_nominal=3600)
    assert len(segs) == 4
