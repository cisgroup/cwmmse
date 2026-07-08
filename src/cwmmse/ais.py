"""Marine Cadastre AIS loader: normalize a subset CSV to [id, time, time_s, lat, lon, category]."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def vessel_category(code) -> str:
    """Coarse category from an AIS VesselType code."""
    try:
        c = int(code)
    except (TypeError, ValueError):
        return "other"
    if 70 <= c <= 79:
        return "cargo"
    if 80 <= c <= 89:
        return "tanker"
    if c == 30:
        return "fishing"
    if c in (31, 32, 52):
        return "towing"
    if 60 <= c <= 69:
        return "passenger"
    return "other"


def load_ais_csv(path: str | Path) -> pd.DataFrame:
    """Load a (pre-subset) Marine Cadastre AIS CSV -> [id, time, time_s, lat, lon, category]."""
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns={"MMSI": "id", "BaseDateTime": "time", "LAT": "lat", "LON": "lon"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time", "lat", "lon", "id"])
    df["time_s"] = (df["time"] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    df["category"] = (
        df["VesselType"].map(vessel_category) if "VesselType" in df.columns else "other"
    )
    return df.sort_values(["id", "time_s"]).reset_index(drop=True)
