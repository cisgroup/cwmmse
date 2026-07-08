"""Multivariate (multiscale) sample entropy — the inner complexity measure of CWMMSE.

Uses the all-channel ``(m+1)`` extension (differs from Ahmed & Mandic 2011 for ``p > 1``).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

__all__ = ["coarse_grain", "mv_sample_entropy", "mmse_profile", "complexity", "DEFAULT_SCALES"]

DEFAULT_SCALES = tuple(range(1, 11))


def coarse_grain(series: NDArray[np.float64], scale: int) -> NDArray[np.float64]:
    """Return the scale-``s`` coarse-grained series (non-overlapping window means).

    Parameters
    ----------
    series : ndarray, shape (N, p)
        Time-major multivariate series (N samples, p channels).
    scale : int
        Window size ``s >= 1``. ``scale == 1`` returns the input unchanged.

    Returns
    -------
    ndarray, shape (floor(N / s), p)
    """
    series = np.asarray(series, dtype=float)
    if series.ndim != 2:
        raise ValueError(f"series must be 2-D (N, p); got shape {series.shape}")
    if scale < 1:
        raise ValueError(f"scale must be >= 1; got {scale}")
    if scale == 1:
        return series
    n_windows = series.shape[0] // scale
    trimmed = series[: n_windows * scale]
    return trimmed.reshape(n_windows, scale, series.shape[1]).mean(axis=1)


def _count_neighbor_pairs(points: NDArray[np.float64], r: float) -> int:
    """Number of ordered pairs ``(i, j)``, ``i != j``, within Chebyshev distance ``r``."""
    if points.shape[0] < 2:
        return 0
    tree = cKDTree(points)
    total = int(tree.count_neighbors(tree, r, p=np.inf))
    return total - points.shape[0]


def mv_sample_entropy(
    series: NDArray[np.float64],
    m: Sequence[int] = (2, 2, 2),
    tau: Sequence[int] = (1, 1, 1),
    r: float = 0.2,
    *,
    normalize: bool = True,
    min_vectors: int = 10,
) -> float:
    """Multivariate sample entropy of a single multivariate series (single scale).

    Parameters
    ----------
    series : ndarray, shape (N, p)
        Time-major multivariate series.
    m, tau : sequence of int, length p
        Per-channel embedding dimensions and time delays.
    r : float
        Tolerance (in normalised units when ``normalize`` is True).
    normalize : bool, keyword-only
        Per-channel z-normalisation before embedding.
    min_vectors : int, keyword-only
        If fewer than this many delay vectors can be formed, return ``0.0``.

    Returns
    -------
    float
        ``-ln(A / B)`` where ``A`` and ``B`` are neighbour counts in the ``(m+1)``- and
        ``m``-embeddings. Returns ``0.0`` for constant signals or vanishing counts.
    """
    series = np.asarray(series, dtype=float)
    if series.ndim != 2:
        raise ValueError(f"series must be 2-D (N, p); got shape {series.shape}")
    n_samples, p = series.shape
    if len(m) != p or len(tau) != p:
        raise ValueError(f"len(m)={len(m)} and len(tau)={len(tau)} must equal p={p}")
    if any(mi < 1 for mi in m) or any(ti < 1 for ti in tau):
        raise ValueError("all entries of m and tau must be >= 1")

    if normalize:
        std = series.std(axis=0)
        if np.any(std < 1e-10):
            return 0.0
        series = (series - series.mean(axis=0)) / std

    max_delay = max(mi * ti for mi, ti in zip(m, tau))
    n_eff = n_samples - max_delay
    if n_eff < min_vectors:
        return 0.0

    cols_m: list[NDArray[np.float64]] = []
    cols_m1: list[NDArray[np.float64]] = []
    for v in range(p):
        for k in range(m[v]):
            col = series[k * tau[v] : n_eff + k * tau[v], v]
            cols_m.append(col)
            cols_m1.append(col)
        cols_m1.append(series[m[v] * tau[v] : n_eff + m[v] * tau[v], v])

    x_m = np.stack(cols_m, axis=1)
    x_m1 = np.stack(cols_m1, axis=1)

    b = _count_neighbor_pairs(x_m, r)
    a = _count_neighbor_pairs(x_m1, r)
    if a == 0 or b == 0:
        return 0.0
    return float(-np.log(a / b))


def mmse_profile(
    series: NDArray[np.float64],
    m: Sequence[int] = (2, 2),
    tau: Sequence[int] = (1, 1),
    r: float = 0.2,
    scales: Sequence[int] = tuple(range(1, 11)),
    *,
    normalize: bool = True,
) -> NDArray[np.float64]:
    """Multiscale profile: :func:`mv_sample_entropy` at each scale after coarse-graining.

    Normalisation is applied independently at each scale.

    Returns
    -------
    ndarray, shape (len(scales),)
    """
    return np.array(
        [
            mv_sample_entropy(coarse_grain(series, s), m, tau, r, normalize=normalize)
            for s in scales
        ]
    )


def complexity(
    series: NDArray[np.float64],
    m: Sequence[int] = (2, 2, 2),
    tau: Sequence[int] = (1, 1, 1),
    r: float = 0.2,
    *,
    scales: Sequence[int] = DEFAULT_SCALES,
    normalize: bool = True,
) -> float:
    """Per-trajectory complexity: multiscale SUM of MvSampEn over ``scales`` (MMSE index).

    Reduces to single-scale MvSampEn when ``scales=(1,)``.
    """
    return float(mmse_profile(series, m, tau, r, scales, normalize=normalize).sum())
