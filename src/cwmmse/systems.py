"""Lorenz and Rössler systems and seeded ensembles of perturbed trajectories.

Used by the numerical-validation experiments.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import odeint

__all__ = ["lorenz", "rossler", "simulate_ensemble"]


def lorenz(
    state: Sequence[float], t: float, sigma: float = 10.0, rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> list[float]:
    """Lorenz system derivative ``[dx, dy, dz]``."""
    x, y, z = state
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


def rossler(
    state: Sequence[float], t: float, a: float = 0.2, b: float = 0.2, c: float = 5.7,
) -> list[float]:
    """Rössler system derivative ``[dx, dy, dz]``."""
    x, y, z = state
    return [-y - z, x + a * y, b + z * (x - c)]


_SYSTEMS = {"lorenz": lorenz, "rossler": rossler}
_DEFAULT_PERTURBATION = {"lorenz": 1.0, "rossler": 0.1}


def simulate_ensemble(
    system: str,
    params: dict[str, float],
    *,
    n_traj: int = 100,
    t_max: float = 500.0,
    n_points: int = 10000,
    keep_last: int = 5000,
    perturbation: float | None = None,
    base_state: Sequence[float] = (1.0, 1.0, 1.0),
    seed: int = 0,
) -> NDArray[np.float64]:
    """Integrate ``n_traj`` trajectories with perturbed initial conditions.

    Each initial condition is ``base_state`` plus uniform noise in
    ``[-perturbation, +perturbation]`` per coordinate; the first
    ``n_points - keep_last`` samples are discarded as transient.

    Parameters
    ----------
    system : {"lorenz", "rossler"}
    params : dict
        Overrides for the system parameters (e.g. ``{"rho": 28}``); unspecified
        use defaults.
    seed : int, keyword-only
        Seed for the initial-condition perturbations.

    Returns
    -------
    ndarray, shape (n_traj, keep_last, 3)
    """
    system = system.lower()
    if system not in _SYSTEMS:
        raise ValueError(f"unknown system {system!r}; choose from {list(_SYSTEMS)}")
    if keep_last > n_points:
        raise ValueError(f"keep_last ({keep_last}) must be <= n_points ({n_points})")
    ode = _SYSTEMS[system]
    if perturbation is None:
        perturbation = _DEFAULT_PERTURBATION[system]

    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, t_max, n_points)
    base = np.asarray(base_state, dtype=float)

    def ode_func(state: Sequence[float], time: float) -> list[float]:
        return ode(state, time, **params)

    out = np.empty((n_traj, keep_last, 3))
    for i in range(n_traj):
        ic = base + rng.uniform(-perturbation, perturbation, size=3)
        solution = odeint(ode_func, ic, t)
        out[i] = solution[-keep_last:]
    return out
