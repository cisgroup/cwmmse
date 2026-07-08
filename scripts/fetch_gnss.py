"""Fetch Nevada Geodetic Laboratory GNSS position series for the crustal-motion case.

Daily East/North/Up (NA plate-fixed) series for plate-interior and plate-boundary stations.
"""
from __future__ import annotations

import io
import subprocess
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "gnss"
HOLDINGS = "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt"
TENV3 = "https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/NA/{sta}.NA.tenv3"
BOXES = {
    "plate interior": (-100.0, -90.0, 39.0, 49.0),
    "plate boundary": (-125.0, -118.0, 34.0, 49.0),
}
MIN_SOL = 3000
MAX_STATIONS = 40
WINDOW = 500
PER_STATION = 6


def _download(url: str) -> bytes | None:
    try:
        with urlopen(url, timeout=120) as r:  # noqa: S310
            return r.read()
    except Exception:  # noqa: BLE001
        out = subprocess.run(["curl", "-sS", "-L", "-m", "120", url], capture_output=True)
        return out.stdout if out.returncode == 0 and out.stdout else None


def _holdings() -> pd.DataFrame:
    txt = _download(HOLDINGS).decode("utf-8", "replace")
    df = pd.read_csv(io.StringIO(txt), sep=r"\s+", usecols=[0, 1, 2, 10],
                     names=["sta", "lat", "lon", "nsol"], skiprows=1)
    df["lon"] = np.where(df["lon"] > 180, df["lon"] - 360, df["lon"])
    return df


def _select(df: pd.DataFrame, box) -> list[str]:
    lo0, lo1, la0, la1 = box
    sel = df[(df.lon >= lo0) & (df.lon <= lo1) & (df.lat >= la0) & (df.lat <= la1)
             & (df.nsol >= MIN_SOL)].sort_values("nsol", ascending=False)
    return sel["sta"].head(MAX_STATIONS).tolist()


def _windows(sta: str) -> list[np.ndarray]:
    blob = _download(TENV3.format(sta=sta))
    if not blob or blob.lstrip().startswith(b"<"):
        return []
    try:
        df = pd.read_csv(io.BytesIO(blob), sep=r"\s+")
    except Exception:  # noqa: BLE001
        return []
    try:
        e = df["_e0(m)"].to_numpy() + df["__east(m)"].to_numpy()
        n = df["____n0(m)"].to_numpy() + df["_north(m)"].to_numpy()
        u = df["u0(m)"].to_numpy() + df["____up(m)"].to_numpy()
    except KeyError:
        return []
    sig = np.column_stack([e, n, u]).astype(float)
    sig = sig[np.isfinite(sig).all(axis=1)]
    if sig.shape[0] < WINDOW:
        return []
    starts = np.linspace(0, sig.shape[0] - WINDOW, PER_STATION).astype(int)
    return [sig[s:s + WINDOW] for s in starts]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = _holdings()
    cache = {}
    for name, box in BOXES.items():
        stations = _select(df, box)
        segs: list[np.ndarray] = []
        for sta in stations:
            segs.extend(_windows(sta))
        if len(segs) >= 3:
            cache[name] = np.asarray(segs, dtype="float32")
            print(f"  {name:<16} stations={len(stations)} segments={len(segs)} window={WINDOW} channels=3")
    np.savez_compressed(OUT / "gnss_segments.npz", **cache)
    print(f"  wrote {OUT / 'gnss_segments.npz'} ({(OUT / 'gnss_segments.npz').stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
