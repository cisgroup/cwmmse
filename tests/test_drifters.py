import numpy as np
import pandas as pd

from cwmmse.drifters import windowed_segments


def _df(times, ve=1.0, vn=1.0, drifter="A"):
    return pd.DataFrame({"ID": drifter, "time": times, "ve": ve, "vn": vn})


def test_windowed_segments_basic_count_and_shape():
    times = pd.date_range("2018-06-01", periods=240, freq="h")
    df = _df(times, ve=np.sin(np.arange(240) * 0.1), vn=np.cos(np.arange(240) * 0.1))
    segs = windowed_segments(df, window=120)
    assert len(segs) == 2
    assert segs[0].shape == (120, 2)


def test_windowed_segments_drops_partial_window():
    df = _df(pd.date_range("2018-06-01", periods=100, freq="h"))
    assert windowed_segments(df, window=120) == []


def test_windowed_segments_skips_gap_inside_window():
    early = list(pd.date_range("2018-06-01", periods=60, freq="h"))
    late = list(pd.date_range("2018-06-20", periods=180, freq="h"))
    df = _df(early + late)
    segs = windowed_segments(df, window=120)
    assert len(segs) == 1
    assert segs[0].shape == (120, 2)


def test_windowed_segments_multiple_drifters():
    times = pd.date_range("2018-06-01", periods=120, freq="h")
    df = pd.concat([_df(times, drifter="A"), _df(times, drifter="B")], ignore_index=True)
    assert len(windowed_segments(df, window=120)) == 2
