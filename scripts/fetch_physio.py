"""Fetch the PTB-XL index CSV (open PhysioNet data) for the physiology CWMMSE case.

Only the index is downloaded; ECG records are streamed on demand via wfdb.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

URL = "https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "physionet"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "ptbxl_database.csv"
    data = subprocess.run(
        ["curl", "-sS", "-L", "-m", "180", "-A", "cwmmse-research/0.1", URL],
        capture_output=True, check=True,
    ).stdout
    dest.write_bytes(data)
    print(f"wrote {dest} ({len(data) // 1024} KB)")


if __name__ == "__main__":
    main()
