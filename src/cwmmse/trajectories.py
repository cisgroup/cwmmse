"""Shared helpers for geographic trajectory ensembles (animals, cyclones, ships).

Turns per-individual lat/lon/time tracks into fixed-length velocity segments for CWMMSE;
velocity (m/s, east/north) is the stationary channel set, unlike absolute position.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

EARTH_RADIUS_M = 6_371_000.0


def local_velocity(lat, lon, t_seconds):
    """East/north velocity components (m/s) between consecutive fixes (equirectangular).

    Returns
    -------
    tuple of ndarray
        ``(vx, vy, dt)``, each of length ``len-1``; steps with ``dt <= 0`` give NaN velocity.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    t = np.asarray(t_seconds, dtype=float)
    latr = np.radians(lat)
    dlon = (np.diff(lon) + 180.0) % 360.0 - 180.0
    dx = EARTH_RADIUS_M * np.cos(latr[:-1]) * np.radians(dlon)
    dy = EARTH_RADIUS_M * np.radians(np.diff(lat))
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        dt_safe = np.where(dt <= 0, np.nan, dt)
        vx = dx / dt_safe
        vy = dy / dt_safe
    return vx, vy, dt


def velocity_windows(
    t_seconds, lat, lon, window: int, dt_nominal: float,
    dt_tol: float = 0.5, min_speed: float = 0.0,
) -> list[NDArray[np.float64]]:
    """Slice one track into non-overlapping ``(window, 2)`` velocity segments.

    A window is accepted only if every consecutive step is spaced within
    ``dt_nominal * (1 +/- dt_tol)`` (regular sampling, no gap) and the mean speed is at
    least ``min_speed`` m/s.
    """
    vx, vy, dt = local_velocity(lat, lon, t_seconds)
    speed = np.hypot(vx, vy)
    lo, hi = dt_nominal * (1 - dt_tol), dt_nominal * (1 + dt_tol)
    segments: list[NDArray[np.float64]] = []
    n = len(vx)
    i = 0
    while i + window <= n:
        sl = slice(i, i + window)
        regular = np.all((dt[sl] >= lo) & (dt[sl] <= hi))
        if regular and not np.isnan(vx[sl]).any() and np.nanmean(speed[sl]) >= min_speed:
            segments.append(np.column_stack([vx[sl], vy[sl]]))
            i += window
        else:
            i += 1
    return segments


def ensemble_velocity_segments(
    df: pd.DataFrame, id_col: str, t_col: str, lat_col: str, lon_col: str,
    window: int, dt_nominal: float, **kwargs,
) -> list[NDArray[np.float64]]:
    """Apply :func:`velocity_windows` to every ``id_col`` group of a normalized frame.

    ``t_col`` must be numeric seconds. Returns the pooled list of segments.
    """
    segments: list[NDArray[np.float64]] = []
    for _, group in df.groupby(id_col, sort=False):
        group = group.sort_values(t_col)
        segments.extend(
            velocity_windows(
                group[t_col].to_numpy(dtype=float),
                group[lat_col].to_numpy(dtype=float),
                group[lon_col].to_numpy(dtype=float),
                window, dt_nominal, **kwargs,
            )
        )
    return segments


def resample_track(t_seconds, lat, lon, dt: float, max_gap: float):
    """Interpolate one (irregularly sampled) track onto a regular ``dt`` grid.

    Duplicate timestamps are dropped. Grid points lying inside an original gap longer
    than ``max_gap`` are set to NaN (so we never interpolate across long data gaps).
    Returns ``(grid, lat, lon)`` or ``None`` if the track is too short.
    """
    t = np.asarray(t_seconds, dtype=float)
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    order = np.argsort(t)
    t, lat, lon = t[order], lat[order], lon[order]
    keep = np.concatenate(([True], np.diff(t) > 0))
    t, lat, lon = t[keep], lat[keep], lon[keep]
    if t.size < 2 or t[-1] <= t[0]:
        return None
    grid = np.arange(t[0], t[-1] + dt, dt)
    grid_lat = np.interp(grid, t, lat)
    grid_lon = np.interp(grid, t, lon)
    j = np.clip(np.searchsorted(t, grid), 1, t.size - 1)
    in_gap = (t[j] - t[j - 1]) > max_gap
    grid_lat[in_gap] = np.nan
    grid_lon[in_gap] = np.nan
    return grid, grid_lat, grid_lon


def resampled_velocity_windows(
    t_seconds, lat, lon, window: int, dt: float, max_gap: float, min_speed: float = 0.0,
) -> list[NDArray[np.float64]]:
    """Resample an irregular track to a regular grid, then slice gap-free velocity windows.

    Use this for irregularly sampled data (animal Argos/GPS, AIS); use
    :func:`velocity_windows` when the data are already regularly sampled.
    """
    out = resample_track(t_seconds, lat, lon, dt, max_gap)
    if out is None:
        return []
    grid, grid_lat, grid_lon = out
    vx, vy, _ = local_velocity(grid_lat, grid_lon, grid)
    speed = np.hypot(vx, vy)
    segments: list[NDArray[np.float64]] = []
    n = len(vx)
    i = 0
    while i + window <= n:
        sl = slice(i, i + window)
        if not np.isnan(vx[sl]).any() and np.nanmean(speed[sl]) >= min_speed:
            segments.append(np.column_stack([vx[sl], vy[sl]]))
            i += window
        else:
            i += 1
    return segments


def ensemble_resampled_segments(
    df: pd.DataFrame, id_col: str, t_col: str, lat_col: str, lon_col: str,
    window: int, dt: float, max_gap: float, **kwargs,
) -> list[NDArray[np.float64]]:
    """Apply :func:`resampled_velocity_windows` to every ``id_col`` group."""
    segments: list[NDArray[np.float64]] = []
    for _, group in df.groupby(id_col, sort=False):
        group = group.sort_values(t_col)
        segments.extend(
            resampled_velocity_windows(
                group[t_col].to_numpy(dtype=float),
                group[lat_col].to_numpy(dtype=float),
                group[lon_col].to_numpy(dtype=float),
                window, dt, max_gap, **kwargs,
            )
        )
    return segments
