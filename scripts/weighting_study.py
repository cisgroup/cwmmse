"""Weighting-justification study: why CWMMSE needs both complexity and diversity.

Compares the ensemble-complexity functionals of :mod:`cwmmse.weighting` on a
controlled grid, hand-built ensembles, and cached real datasets (drifters, orbits).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cwmmse.analysis import ensemble_cwmmse
from cwmmse.weighting import ensemble_functionals

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA = Path(__file__).resolve().parents[1] / "data"
FUNCS = ["mean_mmse", "cluster_entropy", "diversity_x_mean", "cwmmse", "cwmmse_normalized"]
ABBR = ["mean", "H(C)", "HxMean", "CWMMSE", "CWMMSE/H"]


def _labels_k(n: int, k: int) -> np.ndarray:
    return np.repeat(np.arange(k), int(np.ceil(n / k)))[:n]


def _row(name: str, f: dict) -> str:
    return f"  {name:<34} " + " ".join(f"{f[k]:>9.3f}" for k in FUNCS)


def _header() -> str:
    return f"  {'':<34} " + " ".join(f"{a:>9}" for a in ABBR)


def synthetic_grid() -> None:
    n, ks, ss = 100, [1, 2, 4, 5, 10, 20, 50, 100], [0.25, 0.5, 1.0, 2.0, 4.0]
    grids = {f: np.zeros((len(ss), len(ks))) for f in FUNCS}
    for ci, k in enumerate(ks):
        labels = _labels_k(n, k)
        for ri, s in enumerate(ss):
            f = ensemble_functionals(np.full(n, s), labels)
            for key in FUNCS:
                grids[key][ri, ci] = f[key]
    RESULTS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, key, title in zip(axes, ["mean_mmse", "cluster_entropy", "cwmmse"],
                              ["mean MMSE", "cluster entropy H(C)", "CWMMSE"]):
        im = ax.imshow(grids[key], origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(ks)), ks)
        ax.set_yticks(range(len(ss)), ss)
        ax.set_xlabel("# clusters k (diversity)")
        ax.set_ylabel("uniform complexity S")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out = RESULTS / "weighting_grid.png"
    fig.savefig(out, dpi=150)
    print("(1) Controlled grid (uniform S, k equal clusters):")
    print("    mean MMSE depends only on S; cluster entropy only on k; CWMMSE on both "
          "(= S*ln k).")
    print(f"    wrote {out}")


def scenarios() -> None:
    cases = {
        "diverse-simple (10 clusters, S=0.5)": (np.full(50, 0.5), _labels_k(50, 10)),
        "redundant-complex (2 clusters, S=2.0)": (np.full(50, 2.0), _labels_k(50, 2)),
        "balanced (10 clusters, S=2.0)": (np.full(50, 2.0), _labels_k(50, 10)),
    }
    print("\n(2) Hand-built ensembles:")
    print(_header())
    for name, (e, lab) in cases.items():
        print(_row(name, ensemble_functionals(e, lab)))


def real_datasets() -> None:
    rows = []
    try:
        from cwmmse.drifters import load_drifter_csv, windowed_segments
        for region in ["gulf_stream", "sargasso"]:
            path = DATA / "drifters" / f"{region}.csv"
            if path.exists():
                res = ensemble_cwmmse(windowed_segments(load_drifter_csv(path), window=120),
                                      m=(2, 2), r=0.15)
                rows.append((f"drifters/{region}",
                             ensemble_functionals(res["entropies"], res["labels"])))
    except Exception as exc:  # noqa: BLE001
        print("drifters skipped:", exc)
    try:
        from cwmmse.orbits import orbit_segments, parse_tle
        for group in ["starlink", "fengyun-1c-debris"]:
            path = DATA / "orbits" / f"{group}.tle"
            if path.exists():
                segs = orbit_segments(parse_tle(path), n_steps=90, step_seconds=60.0,
                                      max_objects=200)
                res = ensemble_cwmmse(segs, m=(2, 2, 2), tau=(1, 1, 1), r=0.2)
                rows.append((f"orbits/{group}",
                             ensemble_functionals(res["entropies"], res["labels"])))
    except Exception as exc:  # noqa: BLE001
        print("orbits skipped:", exc)
    if rows:
        print("\n(3) Real datasets (recomputed from cached data):")
        print(_header())
        for name, f in rows:
            print(_row(name, f))


def main() -> None:
    synthetic_grid()
    scenarios()
    real_datasets()


if __name__ == "__main__":
    main()
