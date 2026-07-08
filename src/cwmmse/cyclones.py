"""IBTrACS tropical-cyclone best-track data loader.

Normalizes the NOAA IBTrACS CSV to columns [sid, basin, time, time_s, lat, lon].
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_ibtracs(path: str | Path, min_season: int = 2000) -> pd.DataFrame:
    """Load an IBTrACS basin CSV, keeping storms from ``min_season`` onward."""
    df = pd.read_csv(
        path, skiprows=[1], low_memory=False, keep_default_na=False,
        usecols=["SID", "SEASON", "BASIN", "ISO_TIME", "LAT", "LON"],
    )
    df["lat"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["lon"] = pd.to_numeric(df["LON"], errors="coerce")
    df["season"] = pd.to_numeric(df["SEASON"], errors="coerce")
    df["time"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    df = df.dropna(subset=["lat", "lon", "time", "season"])
    df = df[df["season"] >= min_season]
    df["time_s"] = (df["time"] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    return (
        df.rename(columns={"SID": "sid", "BASIN": "basin"})
        [["sid", "basin", "time", "time_s", "lat", "lon"]]
        .reset_index(drop=True)
    )
