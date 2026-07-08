"""Orbital velocity tracks from TLEs (Celestrak) via SGP4 propagation.

Objects are propagated over a fixed window to ECI velocity tracks (km/s), which
form the CWMMSE channel set.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sgp4.api import Satrec


def parse_tle(path: str | Path) -> list[tuple[str, str, str]]:
    """Parse a 2- or 3-line-element file into a list of (name, line1, line2)."""
    lines = [ln.rstrip() for ln in Path(path).read_text().splitlines() if ln.strip()]
    out: list[tuple[str, str, str]] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            out.append(("", lines[i], lines[i + 1]))
            i += 2
        elif (
            i + 2 < len(lines)
            and lines[i + 1].startswith("1 ")
            and lines[i + 2].startswith("2 ")
        ):
            out.append((lines[i].strip(), lines[i + 1], lines[i + 2]))
            i += 3
        else:
            i += 1
    return out


def orbit_segments(
    tles: list[tuple[str, str, str]],
    n_steps: int = 90,
    step_seconds: float = 60.0,
    max_objects: int | None = None,
) -> list[NDArray[np.float64]]:
    """Propagate each TLE from the group's median epoch into a velocity track.

    Parameters
    ----------
    tles : list of (name, line1, line2)
        Parsed TLE triples.
    n_steps : int
        Number of samples in the window.
    step_seconds : float
        Sampling interval, seconds.
    max_objects : int, optional
        Cap on the number of objects propagated.

    Returns
    -------
    list of ndarray
        ``(n_steps, 3)`` ECI velocity arrays (km/s), one per object that
        propagates without error over the whole window.
    """
    sats = []
    for _, line1, line2 in tles[: max_objects or len(tles)]:
        try:
            sats.append(Satrec.twoline2rv(line1, line2))
        except (ValueError, RuntimeError):
            continue
    if not sats:
        return []
    epochs = sorted(s.jdsatepoch + s.jdsatepochF for s in sats)
    common = epochs[len(epochs) // 2]
    start_jd = float(int(common))
    start_fr = common - int(common)

    step_days = step_seconds / 86400.0
    segments: list[NDArray[np.float64]] = []
    for sat in sats:
        track = np.full((n_steps, 3), np.nan)
        ok = True
        for i in range(n_steps):
            err, _r, vel = sat.sgp4(start_jd, start_fr + i * step_days)
            if err != 0:
                ok = False
                break
            track[i] = vel
        if ok and np.isfinite(track).all():
            segments.append(track)
    return segments
