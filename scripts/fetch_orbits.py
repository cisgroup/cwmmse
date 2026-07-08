"""Fetch Celestrak TLE groups for the orbits/debris CWMMSE case.

Saves data/orbits/<group>.tle for Starlink and two debris clouds.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=tle"
GROUPS = ["starlink", "fengyun-1c-debris", "cosmos-2251-debris"]
OUT = Path(__file__).resolve().parents[1] / "data" / "orbits"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for group in GROUPS:
        url = URL.format(group=group)
        dest = OUT / f"{group}.tle"
        data = subprocess.run(
            ["curl", "-sS", "-L", "-m", "120", "-A", "cwmmse-research/0.1", url],
            capture_output=True, check=True,
        ).stdout
        dest.write_bytes(data)
        n = sum(1 for ln in data.decode("utf-8", "ignore").splitlines() if ln.startswith("2 "))
        print(f"  {group:<22} {n:>5} objects -> {dest}")


if __name__ == "__main__":
    main()
