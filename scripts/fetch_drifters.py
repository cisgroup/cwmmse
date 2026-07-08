"""Fetch NOAA Global Drifter Program hourly subsets via ERDDAP.

Downloads two contrasting regions to ``data/drifters/<name>.csv``.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from urllib.request import urlopen

ERDDAP = "https://data.pmel.noaa.gov/generic/erddap/tabledap/gdp_hourly_velocities.csv"
VARS = "ID,time,latitude,longitude,ve,vn"
TIME = "&time>=2018-06-01T00:00:00Z&time<=2018-09-01T00:00:00Z"
REGIONS = {
    "gulf_stream": "&latitude>=35&latitude<=42&longitude>=-70&longitude<=-55",
    "sargasso": "&latitude>=25&latitude<=32&longitude>=-55&longitude<=-40",
}
OUT = Path(__file__).resolve().parents[1] / "data" / "drifters"


def _download(url: str) -> bytes:
    """Fetch a URL, falling back to curl if urllib rejects the query."""
    try:
        with urlopen(url, timeout=180) as response:  # noqa: S310
            return response.read()
    except Exception:  # noqa: BLE001
        return subprocess.run(
            ["curl", "-sS", "-m", "180", url], capture_output=True, check=True
        ).stdout


def _ids(csv_path) -> list[str]:
    """Unique drifter IDs from a fetched region CSV."""
    import pandas as pd
    df = pd.read_csv(csv_path, skiprows=[1])
    return [str(int(x)) for x in pd.to_numeric(df["ID"], errors="coerce").dropna().unique()]


def main() -> None:
    import urllib.parse
    OUT.mkdir(parents=True, exist_ok=True)
    for name, box in REGIONS.items():
        url = f"{ERDDAP}?{VARS}{TIME}{box}"
        print(f"Fetching {name} ...")
        data = _download(url)
        dest = OUT / f"{name}.csv"
        dest.write_bytes(data)
        print(f"  wrote {dest} ({len(data) // 1024} KB)")
        regex = '"(' + "|".join(_ids(dest)) + ')"'
        full_url = f"{ERDDAP}?ID,time,latitude,longitude{TIME}&ID=~{urllib.parse.quote(regex)}"
        full = _download(full_url)
        (OUT / f"{name}_full.csv").write_bytes(full)
        print(f"  wrote {OUT / f'{name}_full.csv'} ({len(full) // 1024} KB)")


if __name__ == "__main__":
    main()
