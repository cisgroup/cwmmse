"""Tests for the figure/IO/segments machinery added for the revision."""
import numpy as np
import pytest

from cwmmse import io_results, plotstyle, segments
from cwmmse.clustering import trajectory_distance_matrix


def test_io_upsert(tmp_path):
    csv = tmp_path / "r.csv"
    io_results.append_row(csv, {"label": "a", "x": 1})
    io_results.append_row(csv, {"label": "b", "x": 2})
    io_results.append_row(csv, {"label": "a", "x": 9, "y": 5})
    rows = io_results._read_rows(csv)
    assert len(rows) == 2
    a = next(r for r in rows if r["label"] == "a")
    assert a["x"] == "9" and a["y"] == "5"


def test_io_save_load(tmp_path):
    p = tmp_path / "a.npz"
    io_results.save_arrays(p, foo=np.arange(3), bar=np.ones((2, 2)))
    z = io_results.load_arrays(p)
    assert list(z["foo"]) == [0, 1, 2] and z["bar"].shape == (2, 2)


def test_plotstyle_palettes():
    assert len(plotstyle.viridis_discrete(4)) == 4
    assert len(plotstyle.okabe_ito(3)) == 3
    assert plotstyle.seq_cmap().name == "viridis"
    assert plotstyle.SEQ_CMAP.name == "viridis"
    assert set(("chaos", "physiology")).issubset(plotstyle.DOMAIN_COLORS)


def test_distance_modes_scale_invariance():
    rng = np.random.default_rng(0)
    base = rng.standard_normal((6, 30, 2))
    scaled = base.copy()
    scaled[0] *= 50.0
    d_raw = trajectory_distance_matrix(base, normalise="raw")
    d_raw2 = trajectory_distance_matrix(scaled, normalise="raw")
    d_shape = trajectory_distance_matrix(base, normalise="shape")
    d_shape2 = trajectory_distance_matrix(scaled, normalise="shape")
    assert np.abs(d_raw - d_raw2).max() > 1.0
    assert np.allclose(d_shape, d_shape2, atol=1e-9)


def test_distance_mode_aliases():
    arr = np.random.default_rng(1).standard_normal((4, 20, 2))
    assert np.allclose(trajectory_distance_matrix(arr, normalise=False),
                       trajectory_distance_matrix(arr, normalise="raw"))
    assert np.allclose(trajectory_distance_matrix(arr, normalise=True),
                       trajectory_distance_matrix(arr, normalise="scale"))
    with pytest.raises(ValueError):
        trajectory_distance_matrix(arr, normalise="bogus")


def test_system_specs_complete():
    for name, spec in segments.SYSTEM_SPECS.items():
        assert set(("m", "tau", "r", "threshold", "domain")).issubset(spec)
        kind, _ = spec["threshold"]
        assert kind in ("frac", "abs")
