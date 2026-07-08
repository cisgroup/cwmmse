import numpy as np

from cwmmse.clustering import (
    cluster_distance_matrix,
    cluster_trajectories,
    trajectory_distance_matrix,
)


def test_cluster_distance_matrix_two_blocks():
    dist = np.full((6, 6), 100.0)
    dist[:3, :3] = 1.0
    dist[3:, 3:] = 1.0
    np.fill_diagonal(dist, 0.0)
    labels = cluster_distance_matrix(dist, threshold=50.0)
    assert len(np.unique(labels)) == 2


def test_auto_cluster_labels_finds_two_blocks():
    from cwmmse.clustering import auto_cluster_labels

    rng = np.random.default_rng(0)
    group_a = rng.normal(0.0, 0.01, (8, 30, 2))
    group_b = 10.0 + rng.normal(0.0, 0.01, (8, 30, 2))
    dist = trajectory_distance_matrix(np.concatenate([group_a, group_b]))
    assert len(np.unique(auto_cluster_labels(dist, criterion="silhouette"))) == 2
    assert len(np.unique(auto_cluster_labels(dist, criterion="gap"))) == 2


def test_distance_matrix_symmetric_with_zero_diagonal():
    rng = np.random.default_rng(0)
    traj = rng.standard_normal((5, 50, 3))
    dist = trajectory_distance_matrix(traj)
    assert dist.shape == (5, 5)
    assert np.allclose(dist, dist.T)
    assert np.allclose(np.diag(dist), 0.0)


def test_cluster_recovers_two_separated_groups():
    rng = np.random.default_rng(0)
    n_steps = 50
    group_a = rng.normal(0.0, 0.01, (4, n_steps, 2))
    group_b = 10.0 + rng.normal(0.0, 0.01, (4, n_steps, 2))
    traj = np.concatenate([group_a, group_b])
    labels = cluster_trajectories(traj, threshold=100.0)
    assert len(np.unique(labels)) == 2
    assert len(np.unique(labels[:4])) == 1
    assert len(np.unique(labels[4:])) == 1
