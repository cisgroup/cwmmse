"""Seismic 3-component waveform helpers for CWMMSE.

Operates on a prepared .npz; the ensemble is fixed-length time windows of one
station's 3-component (Z, N, E) record around a major earthquake.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def load_waveform_npz(path: str | Path) -> dict:
    """Load a prepared waveform .npz: data (N,3), sampling_rate, origin_offset_s."""
    d = np.load(path)
    return {
        "data": d["data"].astype(float),
        "sampling_rate": float(d["sampling_rate"]),
        "origin_offset_s": float(d["origin_offset_s"]),
    }


def window_segments(
    data: NDArray[np.float64], window_samples: int, sampling_rate: float,
    origin_offset_s: float,
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """Non-overlapping ``(window_samples, 3)`` segments and their start time (s since origin).

    ``origin_offset_s`` is the time from the start of ``data`` to the earthquake origin, so a
    window starting at sample ``i`` has time ``i / sampling_rate - origin_offset_s``.
    """
    n = len(data)
    segments: list[NDArray[np.float64]] = []
    start_times: list[float] = []
    i = 0
    while i + window_samples <= n:
        block = data[i : i + window_samples]
        if np.isfinite(block).all():
            segments.append(block)
            start_times.append(i / sampling_rate - origin_offset_s)
        i += window_samples
    return segments, np.array(start_times)
