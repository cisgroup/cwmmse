"""NOAA Global Drifter Program data: load ERDDAP CSV and form fixed-length segments.

Each drifter's hourly ``(ve, vn)`` surface velocity is sliced into non-overlapping,
gap-free windows; velocity avoids the non-stationarity of drifting lat/lon.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

CHANNELS = ("ve", "vn")


def load_drifter_csv(path: str | Path) -> pd.DataFrame:
    """Load an ERDDAP drifter CSV (skips the units row), parsed and sorted by (ID, time)."""
    df = pd.read_csv(path, skiprows=[1])
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values(["ID", "time"]).reset_index(drop=True)


def windowed_segments(
    df: pd.DataFrame,
    window: int = 120,
    channels: Sequence[str] = CHANNELS,
    max_gap_hours: float = 1.5,
) -> list[NDArray[np.float64]]:
    """Slice each drifter into non-overlapping, gap-free windows of ``window`` samples.

    Parameters
    ----------
    df : pandas.DataFrame
        Drifter records with ``ID``, ``time`` and the channel columns.
    window : int
        Samples per segment.
    channels : Sequence[str]
        Velocity columns to extract.
    max_gap_hours : float
        Maximum spacing between consecutive samples for a window to count as contiguous.

    Returns
    -------
    list of ndarray
        ``(window, len(channels))`` float arrays, NaN-free and contiguously sampled.
    """
    segments: list[NDArray[np.float64]] = []
    for _, group in df.groupby("ID", sort=False):
        times = group["time"].to_numpy()
        values = group[list(channels)].to_numpy(dtype=float)
        n = len(group)
        i = 0
        while i + window <= n:
            block_times = times[i : i + window]
            gaps_h = np.diff(block_times).astype("timedelta64[s]").astype(float) / 3600.0
            block = values[i : i + window]
            if np.all((gaps_h > 0) & (gaps_h <= max_gap_hours)) and not np.isnan(block).any():
                segments.append(block)
                i += window
            else:
                i += 1
    return segments
