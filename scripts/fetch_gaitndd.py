"""Fetch the PhysioNet gaitndd database (gait in neurodegenerative disease).

Open access (ODC-By); z-normalises the ground-reaction force per record and
stores fixed-length windows in ``data/gaitndd/gaitndd_segments.npz`` (one
(n, WINDOW, 2) array per group).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb

OUT = Path(__file__).resolve().parents[1] / "data" / "gaitndd"
GROUPS = {"control": "control", "als": "ALS", "hunt": "Huntington", "park": "Parkinson"}
WINDOW = 1500
PER_RECORD = 12
TRIM = 1500


def _records() -> list[str]:
    n = {"control": 16, "als": 13, "hunt": 20, "park": 15}
    return [f"{p}{i}" for p, c in n.items() for i in range(1, c + 1)]


def _windows(sig: np.ndarray) -> list[np.ndarray]:
    """Per-channel z-normalise the whole record, then cut PER_RECORD evenly-spaced windows."""
    finite = np.isfinite(sig).all(axis=1)
    sig = sig[finite]
    if sig.shape[0] < TRIM * 2 + WINDOW:
        return []
    sig = sig[TRIM:sig.shape[0] - TRIM]
    std = sig.std(axis=0)
    if np.any(std < 1e-9):
        return []
    sig = (sig - sig.mean(axis=0)) / std
    starts = np.linspace(0, sig.shape[0] - WINDOW, PER_RECORD).astype(int)
    return [sig[s:s + WINDOW] for s in starts]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[np.ndarray]] = {name: [] for name in GROUPS.values()}
    for rec in _records():
        prefix = "".join(c for c in rec if not c.isdigit())
        name = GROUPS[prefix]
        try:
            r = wfdb.rdrecord(rec, pn_dir="gaitndd")
        except Exception as e:  # noqa: BLE001
            print(f"  {rec}: skip ({e!r:.60})"); continue
        buckets[name].extend(_windows(np.asarray(r.p_signal, dtype=float)))
    cache = {}
    for name, segs in buckets.items():
        if len(segs) >= 3:
            cache[name] = np.asarray(segs, dtype="float32")
            print(f"  {name:<12} n={len(segs)} window={WINDOW} channels=2")
    np.savez_compressed(OUT / "gaitndd_segments.npz", **cache)
    print(f"  wrote {OUT / 'gaitndd_segments.npz'} ({(OUT / 'gaitndd_segments.npz').stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
