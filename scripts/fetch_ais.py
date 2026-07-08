"""Fetch and subset one day of Marine Cadastre AIS data.

Open U.S. Coast Guard data, filtered to the Los Angeles / Long Beach approaches.
"""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2022/AIS_2022_07_01.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "ais"
BBOX = dict(lat_min=33.4, lat_max=33.9, lon_min=-118.45, lon_max=-117.9)
COLS = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "VesselType"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    zip_path = OUT / "ais_day.zip"
    if not zip_path.exists():
        print("downloading ~330 MB AIS daily file ...")
        data = subprocess.run(
            ["curl", "-sS", "-L", "-m", "600", "-A", "cwmmse-research/0.1", URL],
            capture_output=True, check=True,
        ).stdout
        zip_path.write_bytes(data)
    zf = zipfile.ZipFile(zip_path)
    csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
    print(f"reading {csv_name} in chunks and filtering to bbox ...")
    kept = []
    with zf.open(csv_name) as handle:
        for chunk in pd.read_csv(handle, usecols=COLS, chunksize=500_000, low_memory=False):
            mask = (
                chunk.LAT.between(BBOX["lat_min"], BBOX["lat_max"])
                & chunk.LON.between(BBOX["lon_min"], BBOX["lon_max"])
            )
            kept.append(chunk[mask])
    subset = pd.concat(kept, ignore_index=True)
    dest = OUT / "ais_subset.csv.gz"
    subset.to_csv(dest, index=False, compression="gzip")
    print(f"subset: {len(subset):,} rows, {subset.MMSI.nunique()} vessels -> {dest}")


if __name__ == "__main__":
    main()
