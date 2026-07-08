"""Trajectory clustering: the between-trajectory diversity layer of CWMMSE.

Equal-length, time-aligned trajectories are compared by time-summed point-wise
Euclidean distance and grouped with hierarchical (Ward) linkage cut at ``threshold``.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

__all__ = [
    "trajectory_distance_matrix",
    "cluster_distance_matrix",
    "cluster_trajectories",
    "auto_cluster_labels",
]


def trajectory_distance_matrix(
    trajectories: NDArray[np.float64], normalise=False
) -> NDArray[np.float64]:
    """Symmetric ``(n, n)`` matrix of point-wise Euclidean distances between trajectories.

    Parameters
    ----------
    trajectories : ndarray, shape (n, T, d)
        ``n`` time-aligned trajectories of equal length ``T`` in ``d`` dimensions.
    normalise : {False, True, 'raw', 'scale', 'shape'}, default False
        Distance convention. ``False``/``'raw'``: per-timestep distance summed over time
        on raw inputs (scale- and length-dependent). ``True``/``'scale'``: per-channel
        standardisation across the whole ensemble, then averaged over time (unit- and
        length-free, keeps relative amplitude between trajectories). ``'shape'``: per-channel
        standardisation by each trajectory's own mean/std, then averaged over time
        (scale- and amplitude-free, shape only).
    """
    traj = np.asarray(trajectories, dtype=float)
    if traj.ndim != 3:
        raise ValueError(f"trajectories must be 3-D (n, T, d); got shape {traj.shape}")
    mode = {False: "raw", True: "scale"}.get(normalise, normalise)
    if mode not in ("raw", "scale", "shape"):
        raise ValueError(f"normalise must be one of raw/scale/shape; got {normalise!r}")
    if mode == "scale":
        mean = traj.mean(axis=(0, 1), keepdims=True)
        std = traj.std(axis=(0, 1), keepdims=True)
        traj = (traj - mean) / np.where(std < 1e-12, 1.0, std)
    elif mode == "shape":
        mean = traj.mean(axis=1, keepdims=True)
        std = traj.std(axis=1, keepdims=True)
        traj = (traj - mean) / np.where(std < 1e-12, 1.0, std)
    n = traj.shape[0]
    dist = np.zeros((n, n))
    for i in range(n):
        per_t = np.linalg.norm(traj - traj[i], axis=2)
        dist[i] = per_t.sum(axis=1) if mode == "raw" else per_t.mean(axis=1)
    np.fill_diagonal(dist, 0.0)
    return (dist + dist.T) / 2.0


def cluster_distance_matrix(
    dist: NDArray[np.float64], threshold: float, method: str = "ward"
) -> NDArray[np.int_]:
    """Hierarchical clustering from a precomputed ``(n, n)`` distance matrix (abs threshold)."""
    n = dist.shape[0]
    if n < 2:
        return np.ones(n, dtype=int)
    linkage_matrix = linkage(squareform(dist, checks=False), method=method)
    return fcluster(linkage_matrix, t=threshold, criterion="distance")


def cluster_trajectories(
    trajectories: NDArray[np.float64], threshold: float, method: str = "ward",
    normalise: bool = False,
) -> NDArray[np.int_]:
    """Hierarchical clustering of trajectories; returns integer labels ``1..k``."""
    traj = np.asarray(trajectories, dtype=float)
    if traj.shape[0] == 1:
        return np.array([1])
    return cluster_distance_matrix(
        trajectory_distance_matrix(traj, normalise=normalise), threshold, method
    )


def auto_cluster_labels(
    dist: NDArray[np.float64], criterion: str = "silhouette", k_max: int = 20,
    method: str = "ward",
) -> NDArray[np.int_]:
    """Parameter-free clustering: choose the cut without a hand-set threshold.

    ``criterion="silhouette"`` picks ``k`` in ``2..k_max`` maximising the mean silhouette on
    the precomputed distances; ``criterion="gap"`` cuts at the largest gap between consecutive
    Ward merge heights.
    """
    n = dist.shape[0]
    if n < 3:
        return np.ones(n, dtype=int)
    linkage_matrix = linkage(squareform(dist, checks=False), method=method)
    if criterion == "gap":
        heights = linkage_matrix[:, 2]
        g = int(np.argmax(np.diff(heights)))
        cut = 0.5 * (heights[g] + heights[g + 1])
        return fcluster(linkage_matrix, t=cut, criterion="distance")
    if criterion == "silhouette":
        from sklearn.metrics import silhouette_score

        best_k, best_score = 2, -1.0
        for k in range(2, min(k_max, n - 1) + 1):
            labels = fcluster(linkage_matrix, t=k, criterion="maxclust")
            if len(np.unique(labels)) < 2:
                continue
            score = silhouette_score(dist, labels, metric="precomputed")
            if score > best_score:
                best_score, best_k = score, k
        return fcluster(linkage_matrix, t=best_k, criterion="maxclust")
    raise ValueError(f"unknown criterion {criterion!r}; use 'silhouette' or 'gap'")
