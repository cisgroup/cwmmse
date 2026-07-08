"""Clustering-threshold robustness for CWMMSE.

Sweeps the clustering threshold and parameter-free cluster-count rules to check each
dataset's between-group CWMMSE contrast is stable. Data: ECG cohorts, drifters, orbits.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cwmmse.clustering import (
    auto_cluster_labels,
    cluster_distance_matrix,
    trajectory_distance_matrix,
)
from cwmmse.entropy import mv_sample_entropy
from cwmmse.weighting import ensemble_functionals

DATA = Path(__file__).resolve().parents[1] / "data"
RESULTS = Path(__file__).resolve().parents[1] / "results"
FRACS = np.round(np.linspace(0.15, 0.60, 10), 3)


def _entropies(arr, m, tau, r):
    return np.array([mv_sample_entropy(s, m, tau, r) for s in arr])


def build_groups() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    groups: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cache = DATA / "physionet" / "ecg_cache.npz"
    if cache.exists():
        z = np.load(cache)
        groups["ECG/NORM"] = (z["NORM_entropies"], z["NORM_dist"])
        groups["ECG/MI"] = (z["MI_entropies"], z["MI_dist"])
    try:
        from cwmmse.drifters import load_drifter_csv, windowed_segments
        for region in ["gulf_stream", "sargasso"]:
            p = DATA / "drifters" / f"{region}.csv"
            if p.exists():
                arr = np.asarray(windowed_segments(load_drifter_csv(p), window=120))
                groups[f"drifters/{region}"] = (
                    _entropies(arr, (2, 2), (1, 1), 0.15), trajectory_distance_matrix(arr))
    except Exception as exc:  # noqa: BLE001
        print("drifters skipped:", exc)
    try:
        from cwmmse.orbits import orbit_segments, parse_tle
        for g in ["starlink", "fengyun-1c-debris"]:
            p = DATA / "orbits" / f"{g}.tle"
            if p.exists():
                arr = np.asarray(orbit_segments(parse_tle(p), 90, 60.0, 200))
                groups[f"orbits/{g}"] = (
                    _entropies(arr, (2, 2, 2), (1, 1, 1), 0.2), trajectory_distance_matrix(arr))
    except Exception as exc:  # noqa: BLE001
        print("orbits skipped:", exc)
    return groups


def sweep(entropies, dist):
    out = []
    for frac in FRACS:
        labels = cluster_distance_matrix(dist, frac * dist.max())
        out.append((frac, ensemble_functionals(entropies, labels)["cwmmse"]))
    return out


def auto(entropies, dist, criterion):
    labels = auto_cluster_labels(dist, criterion=criterion)
    return int(len(np.unique(labels))), ensemble_functionals(entropies, labels)["cwmmse"]


def main() -> None:
    groups = build_groups()
    contrasts = [
        ("ECG/NORM", "ECG/MI"),
        ("drifters/sargasso", "drifters/gulf_stream"),
        ("orbits/fengyun-1c-debris", "orbits/starlink"),
    ]
    contrasts = [(a, b) for a, b in contrasts if a in groups and b in groups]
    sweeps = {name: sweep(e, d) for name, (e, d) in groups.items()}

    print(f"Threshold sweep (frac in [{FRACS[0]}, {FRACS[-1]}]); contrast = first - second:\n")
    for a, b in contrasts:
        ca = np.array([v for _, v in sweeps[a]])
        cb = np.array([v for _, v in sweeps[b]])
        holds = ca > cb
        frac_hold = FRACS[holds]
        rng = f"[{frac_hold.min():.2f}, {frac_hold.max():.2f}]" if holds.any() else "none"
        print(f"  {a:>26} > {b:<24}  holds at {int(holds.sum())}/{len(FRACS)} fracs, range {rng}")
        for crit in ("silhouette", "gap"):
            ka, va = auto(*groups[a], crit)
            kb, vb = auto(*groups[b], crit)
            verdict = "holds" if va > vb else "FLIPS"
            print(f"      {crit:<11} {a.split('/')[-1]}(k={ka}, {va:.3f}) vs "
                  f"{b.split('/')[-1]}(k={kb}, {vb:.3f}) -> {verdict}")

    RESULTS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(contrasts), figsize=(5 * len(contrasts), 4))
    for ax, (a, b) in zip(np.atleast_1d(axes), contrasts):
        for name in (a, b):
            ax.plot(FRACS, [v for _, v in sweeps[name]], marker="o", label=name)
        ax.set_xlabel("clustering threshold frac")
        ax.set_ylabel("CWMMSE")
        ax.set_title(f"{a.split('/')[0]}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = RESULTS / "threshold_robustness.png"
    fig.savefig(out, dpi=150)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
