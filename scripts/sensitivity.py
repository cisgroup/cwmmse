"""Sensitivity of the CWMMSE contrasts to the linkage rule, the clustering resolution
and the sample-entropy parameters (tolerance r, embedding m), using cached distance
matrices and segments.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cwmmse import io_results as io
from cwmmse import segments as S
from cwmmse.clustering import cluster_distance_matrix
from cwmmse.entropy import mv_sample_entropy
from cwmmse.weighting import ensemble_functionals

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
RES = Path(__file__).resolve().parents[1] / "results"

CONTRASTS = [("drifters", "sargasso", "gulf_stream"),
             ("ecg", "NORM", "MI"),
             ("orbits", "Fengyun-1C debris", "Starlink")]


def cwmmse_of(ent, dist, method, frac=0.3):
    lab = cluster_distance_matrix(dist, frac * dist.max(), method=method) if dist.max() > 0 \
        else np.ones(len(ent), dtype=int)
    return ensemble_functionals(ent, lab)["cwmmse"]


def linkage_robustness():
    print("Linkage robustness (CWMMSE contrast a>b):")
    for sysname, a, b in CONTRASTS:
        z = np.load(CACHE / f"{sysname}.npz", allow_pickle=True)
        for method in ("ward", "average", "complete"):
            ca = cwmmse_of(z[f"{a}__entropies"], z[f"{a}__dist_raw"], method)
            cb = cwmmse_of(z[f"{b}__entropies"], z[f"{b}__dist_raw"], method)
            io.append_row(RES / "sensitivity_linkage.csv", {
                "label": f"{sysname}:{method}", "system": sysname, "linkage": method,
                "cwmmse_a": round(ca, 4), "cwmmse_b": round(cb, 4), "holds": bool(ca > cb)}, key="label")
            print(f"  {sysname:<9} {method:<9} a={ca:.3f} b={cb:.3f} holds={ca > cb}")


RESOLUTIONS = tuple(round(0.15 + 0.05 * i, 2) for i in range(10))  # 0.15, 0.20, ..., 0.60


def cwmmse_and_k(ent, dist, method, frac):
    """CWMMSE and the number of clusters k at the relative resolution ``frac``.

    The cut height is ``frac`` times the largest pairwise distance of the ensemble, so
    k is an outcome of the resolution, the linkage rule and the data, never an input.
    """
    lab = cluster_distance_matrix(dist, frac * dist.max(), method=method) if dist.max() > 0 \
        else np.ones(len(ent), dtype=int)
    return ensemble_functionals(ent, lab)["cwmmse"], int(np.unique(lab).size)


def resolution_robustness():
    """Featured contrasts across the clustering resolution and the linkage rule.

    Writes CWMMSE and the resulting cluster count k of both groups of each contrast for
    ten resolutions and three linkage rules to ``results/sensitivity_resolution.csv``.
    Deterministic: it reads the cached entropies and raw distance matrices only.
    """
    print("\nResolution x linkage robustness (CWMMSE (k); contrast a>b):")
    for sysname, a, b in CONTRASTS:
        z = np.load(CACHE / f"{sysname}.npz", allow_pickle=True)
        for method in ("ward", "average", "complete"):
            for frac in RESOLUTIONS:
                ca, ka = cwmmse_and_k(z[f"{a}__entropies"], z[f"{a}__dist_raw"], method, frac)
                cb, kb = cwmmse_and_k(z[f"{b}__entropies"], z[f"{b}__dist_raw"], method, frac)
                io.append_row(RES / "sensitivity_resolution.csv", {
                    "label": f"{sysname}:{method}:{frac:.2f}", "system": sysname,
                    "linkage": method, "resolution": frac,
                    "cwmmse_a": round(ca, 4), "k_a": ka,
                    "cwmmse_b": round(cb, 4), "k_b": kb, "holds": bool(ca > cb)}, key="label")
                print(f"  {sysname:<9} {method:<9} {frac:.2f} a={ca:.3f} ({ka}) "
                      f"b={cb:.3f} ({kb}) holds={ca > cb}")


def rm_robustness():
    print("\nr,m robustness on ECG and drifters (CWMMSE contrast a>b):")
    cfgs = {
        "ecg": ("NORM", "MI", [(2, 2, 2), (3, 3, 3)], (1, 1, 1)),
        "drifters": ("sargasso", "gulf_stream", [(2, 2), (3, 3)], (1, 1)),
    }
    for sysname, (a, b, ms, tau) in cfgs.items():
        z = np.load(CACHE / f"{sysname}.npz", allow_pickle=True)
        groups = S.load_system(sysname)
        for m in ms:
            for r in (0.10, 0.15, 0.20):
                ea = np.array([mv_sample_entropy(s, m, tau, r) for s in groups[a]])
                eb = np.array([mv_sample_entropy(s, m, tau, r) for s in groups[b]])
                ca = cwmmse_of(ea, z[f"{a}__dist_raw"], "ward")
                cb = cwmmse_of(eb, z[f"{b}__dist_raw"], "ward")
                io.append_row(RES / "sensitivity_rm.csv", {
                    "label": f"{sysname}:m{''.join(map(str, m))}:r{r}", "system": sysname,
                    "m": str(m), "r": r, "cwmmse_a": round(ca, 4), "cwmmse_b": round(cb, 4),
                    "holds": bool(ca > cb)}, key="label")
                print(f"  {sysname:<9} m={m} r={r} a={ca:.3f} b={cb:.3f} holds={ca > cb}")


def main():
    RES.mkdir(exist_ok=True)
    linkage_robustness()
    resolution_robustness()
    rm_robustness()
    print("\nWrote sensitivity_linkage.csv, sensitivity_resolution.csv, sensitivity_rm.csv")


if __name__ == "__main__":
    main()
