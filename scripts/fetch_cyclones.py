"""Fetch IBTrACS tropical-cyclone best-track CSVs per basin from open NOAA data.

Saves one CSV per basin for North Atlantic, East Pacific, and West Pacific.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

BASE = (
    "https://www.ncei.noaa.gov/data/"
    "international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.{basin}.list.v04r01.csv"
)
BASINS = ["NA", "EP", "WP"]
OUT = Path(__file__).resolve().parents[1] / "data" / "cyclones"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for basin in BASINS:
        url = BASE.format(basin=basin)
        dest = OUT / f"ibtracs.{basin}.csv"
        print(f"Fetching {basin} ...")
        data = subprocess.run(
            ["curl", "-sS", "-L", "-m", "180", "-A", "cwmmse-research/0.1", url],
            capture_output=True, check=True,
        ).stdout
        dest.write_bytes(data)
        print(f"  wrote {dest} ({len(data) // 1024} KB)")


if __name__ == "__main__":
    main()
