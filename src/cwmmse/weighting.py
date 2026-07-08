"""A family of ensemble-complexity functionals justifying the CWMMSE weighting.

``cwmmse = sum_i (-p_i ln p_i) S_i`` is Guiaşu's (1971) weighted entropy of the
ensemble's cluster distribution, with within-cluster complexity ``S_i`` as each
outcome's utility weight.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def ensemble_functionals(entropies: NDArray[np.float64], labels: NDArray) -> dict:
    """Compute the family of ensemble-complexity functionals for one labelled ensemble."""
    entropies = np.asarray(entropies, dtype=float)
    labels = np.asarray(labels)
    n = labels.shape[0]
    unique, counts = np.unique(labels, return_counts=True)
    p = counts / n
    cluster_means = np.array([entropies[labels == c].mean() for c in unique])
    contributions = -p * np.log(p)
    cluster_entropy = float(contributions.sum())
    mean_mmse = float(entropies.mean())
    cwmmse = float(np.sum(contributions * cluster_means))
    return {
        "mean_mmse": mean_mmse,
        "cluster_entropy": cluster_entropy,
        "diversity_x_mean": cluster_entropy * mean_mmse,
        "cwmmse": cwmmse,
        "cwmmse_normalized": cwmmse / cluster_entropy if cluster_entropy > 0 else 0.0,
    }
