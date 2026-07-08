"""CWMMSE: Clustering-Weighted Multivariate Multiscale Sample Entropy.

Complexity of an ensemble of trajectories, combining within-trajectory sample
entropy with between-trajectory clustering diversity.
"""
from cwmmse.aggregate import cluster_proportions, cwmmse, tscsi
from cwmmse.clustering import cluster_trajectories, trajectory_distance_matrix
from cwmmse.entropy import coarse_grain, complexity, mmse_profile, mv_sample_entropy
from cwmmse.systems import lorenz, rossler, simulate_ensemble

__all__ = [
    "coarse_grain",
    "mv_sample_entropy",
    "mmse_profile",
    "complexity",
    "cwmmse",
    "tscsi",
    "cluster_proportions",
    "trajectory_distance_matrix",
    "cluster_trajectories",
    "lorenz",
    "rossler",
    "simulate_ensemble",
]
__version__ = "0.1.0"
