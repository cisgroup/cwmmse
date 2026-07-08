"""Derive the small committed data artifacts (slim IBTrACS CSVs, turbulence sample).

Both derivations are idempotent; the IBTrACS source comes from ``fetch_cyclones.py`` and
the turbulence source is the committed ``data_{laminar,turbulent}.npz`` pair.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
IBTRACS_COLS = ["SID", "SEASON", "BASIN", "ISO_TIME", "LAT", "LON"]
TURB_SAMPLE_N = 1500
SEED = 0


def slim_ibtracs(min_season: int = 2000) -> None:
    """Rewrite each basin CSV to the six loader columns + units row + storms since ``min_season``."""
    import pandas as pd

    cyc = DATA / "cyclones"
    for basin in ("NA", "EP", "WP"):
        path = cyc / f"ibtracs.{basin}.csv"
        if not path.exists():
            print(f"  skip {basin}: {path} absent (run fetch_cyclones.py first)")
            continue
        df = pd.read_csv(path, usecols=IBTRACS_COLS, dtype=str,
                         keep_default_na=False, low_memory=False)
        units = df.iloc[[0]]
        data = df.iloc[1:]
        season = pd.to_numeric(data["SEASON"], errors="coerce")
        data = data[season >= min_season]
        out = pd.concat([units, data], ignore_index=True)[IBTRACS_COLS]
        out.to_csv(path, index=False)
        print(f"  slimmed {basin}: {len(data)} fixes since {min_season} -> {path.stat().st_size // 1024} KB")


def make_turbulence_sample(n: int = TURB_SAMPLE_N, seed: int = SEED) -> None:
    """Write a small ``turbulence_sample.npz`` (float32) from the full laminar/turbulent pair."""
    turb = DATA / "turbulence"
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {}
    for name in ("laminar", "turbulent"):
        full = turb / f"data_{name}.npz"
        if not full.exists():
            print(f"  skip turbulence sample: {full} absent")
            return
        traj = np.load(full)["trajectory"]
        take = min(n, traj.shape[0])
        idx = np.sort(rng.choice(traj.shape[0], size=take, replace=False))
        arrays[name] = traj[idx].astype(np.float32)
    dest = turb / "turbulence_sample.npz"
    np.savez_compressed(dest, **arrays)
    print(f"  wrote {dest} ({dest.stat().st_size // 1024} KB, {take}/regime)")


def main() -> None:
    print("Slimming IBTrACS basin CSVs ...")
    slim_ibtracs()
    print("Building turbulence sample ...")
    make_turbulence_sample()


if __name__ == "__main__":
    main()
