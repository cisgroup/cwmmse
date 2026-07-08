"""Cluster-weighting layer: combine per-trajectory entropy with cluster structure.

.. math::
   S_\\text{CWMMSE} = \\sum_{i=1}^{k} \\bigl(-p_i \\ln p_i\\bigr)\\, S_i,
   \\qquad p_i = |C_i| / N,

with ``S_i`` the mean entropy of cluster ``i`` and ``p_i`` its relative frequency.
The ``-p_i ln p_i`` factor is the Guiaşu weighted entropy, not a convex weight.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["cluster_proportions", "cwmmse", "tscsi"]


def cluster_proportions(labels: NDArray) -> NDArray[np.float64]:
    """Relative frequency ``p_i = |C_i| / N`` of each cluster (order: sorted labels)."""
    labels = np.asarray(labels)
    _, counts = np.unique(labels, return_counts=True)
    return counts / labels.shape[0]


def cwmmse(entropies: NDArray[np.float64], labels: NDArray):
    """Clustering-weighted MMSE.

    Parameters
    ----------
    entropies : ndarray, shape (N,) or (N, S)
        Per-trajectory entropy: a scalar each, or a profile over ``S`` scales.
    labels : ndarray, shape (N,)
        Cluster label per trajectory.

    Returns
    -------
    float or ndarray, shape (S,)
        Scalar for 1-D ``entropies``; a per-scale vector for 2-D ``entropies``.
    """
    entropies = np.asarray(entropies, dtype=float)
    labels = np.asarray(labels)
    if entropies.shape[0] != labels.shape[0]:
        raise ValueError("entropies and labels must share the first dimension")
    n = labels.shape[0]
    total = np.zeros(entropies.shape[1:], dtype=float)
    for c in np.unique(labels):
        idx = labels == c
        p_i = idx.sum() / n
        s_i = entropies[idx].mean(axis=0)
        total += -p_i * np.log(p_i) * s_i
    return total if total.ndim else float(total)


def tscsi(labels: NDArray) -> float:
    """Time-Series Clustering Structure Index in ``[0, 1]``.

    Normalised Shannon entropy of the cluster-size distribution: ``0`` when all
    trajectories fall in one cluster, ``1`` when every trajectory is its own cluster.
    """
    labels = np.asarray(labels)
    n = labels.shape[0]
    if n <= 1:
        return 0.0
    p = cluster_proportions(labels)
    h = -np.sum(p * np.log(p))
    return float(h / np.log(n))
