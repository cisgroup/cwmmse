"""One-call ensemble CWMMSE: per-segment entropy, clustering, and weighting."""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from cwmmse.aggregate import cwmmse, tscsi
from cwmmse.clustering import trajectory_distance_matrix
from cwmmse.entropy import mv_sample_entropy


def ensemble_cwmmse(
    segments, m=(2, 2), tau=(1, 1), r=0.15, threshold_frac=0.3, normalise=False
) -> dict:
    """CWMMSE of an ensemble of equal-length trajectory segments.

    Parameters
    ----------
    segments : sequence of (window, d) arrays or (n, window, d) array
        Equal-length trajectory segments.
    m, tau, r : optional
        Multivariate sample-entropy parameters.
    threshold_frac : float, default 0.3
        Hierarchical-clustering cut as a fraction of the max pairwise distance.
    normalise : bool, default False
        Distance convention. False = raw summed-Euclidean; True =
        per-channel-standardised, time-averaged (scale-free, shape-based). See
        ``clustering.trajectory_distance_matrix``.

    Returns
    -------
    dict
        Keys n, k (clusters), tscsi, avg_mmse, cwmmse, entropies (per segment),
        labels, and the precomputed distance matrix ``dist``.
    """
    arr = np.asarray(segments, dtype=float)
    if arr.ndim != 3 or arr.shape[0] < 2:
        raise ValueError("need at least 2 equal-length segments shaped (n, window, d)")
    entropies = np.array([mv_sample_entropy(s, m, tau, r) for s in arr])
    dist = trajectory_distance_matrix(arr, normalise=normalise)
    d_max = dist.max()
    if d_max == 0:
        labels = np.ones(len(arr), dtype=int)
    else:
        labels = fcluster(
            linkage(squareform(dist, checks=False), method="ward"),
            t=threshold_frac * d_max, criterion="distance",
        )
    return {
        "n": int(len(arr)),
        "k": int(len(np.unique(labels))),
        "tscsi": tscsi(labels),
        "avg_mmse": float(entropies.mean()),
        "cwmmse": float(cwmmse(entropies, labels)),
        "entropies": entropies,
        "labels": labels,
        "dist": dist,
    }
