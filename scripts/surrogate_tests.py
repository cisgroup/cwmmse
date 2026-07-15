"""Surrogate/null tests showing CWMMSE responds to nonlinear ensemble structure, not chance.

Uses IAAFT spectrum-matched surrogates (Schreiber-Schmitz 1996) and a
complexity-permutation null whose mean equals the separable product H(C).meanS.
"""
from __future__ import annotations

import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")  # 1 BLAS thread/worker so N_WORKERS processes == N_WORKERS cores

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cwmmse import io_results as io
from cwmmse import plotstyle as ps
from cwmmse import segments as S
from cwmmse.clustering import trajectory_distance_matrix
from cwmmse.entropy import mv_sample_entropy
from cwmmse.weighting import ensemble_functionals
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

RESULTS = Path(__file__).resolve().parents[1] / "results"
IMG = Path(__file__).resolve().parents[1] / "images"

IAAFT_CASES = [
    ("chaos", "Lorenz chaotic", 60), ("chaos", "Rossler chaotic", 60),
    ("drifters", "gulf_stream", 50), ("drifters", "sargasso", 50),
    ("ecg", "NORM", 40), ("ecg", "MI", 40),
]
K_SURR = 999      # surrogate ensembles per case; 999 gives a valid plus-one Monte-Carlo p down to 0.001
N_WORKERS = 6     # parallel worker processes for the (slow) IAAFT scoring
B_PERM = 3000


def iaaft(x, n_iter=100, rng=None):
    x = np.asarray(x, float)
    n = len(x)
    amp = np.abs(np.fft.rfft(x))
    sorted_x = np.sort(x)
    s = rng.permutation(x)
    for _ in range(n_iter):
        phase = np.angle(np.fft.rfft(s))
        s = np.fft.irfft(amp * np.exp(1j * phase), n=n)
        s = sorted_x[np.argsort(np.argsort(s))]
    return s


def surrogate_arr(arr, rng):
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        for c in range(arr.shape[2]):
            out[i, :, c] = iaaft(arr[i, :, c], 100, rng)
    return out


def cluster(dist, frac=0.3):
    if dist.max() == 0:
        return np.ones(dist.shape[0], dtype=int)
    Z = linkage(squareform(dist, checks=False), method="ward")
    return fcluster(Z, t=frac * dist.max(), criterion="distance")


def ensemble_cw(arr, m, tau, r):
    ent = np.array([mv_sample_entropy(s, m, tau, r) for s in arr])
    lab = cluster(trajectory_distance_matrix(arr))
    f = ensemble_functionals(ent, lab)
    return f["cwmmse"], f["mean_mmse"], ent


def _iaaft_chunk(arr, m, tau, r, seed_ints):
    """Score a batch of IAAFT surrogates; each uses its own default_rng(seed) so the
    surrogates are independent and reproducible regardless of run order or parallelism."""
    out = []
    for si in seed_ints:
        rng = np.random.default_rng(int(si))
        cw, mn, _ = ensemble_cw(surrogate_arr(arr, rng), m, tau, r)
        out.append((cw, mn))
    return out


def run_iaaft(rng=None):
    """IAAFT surrogate null: K_SURR independent, per-surrogate-seeded surrogates scored in
    parallel over N_WORKERS cores. The p-value is the plus-one Monte-Carlo rank p, valid for
    K_SURR surrogates. (rng is unused; kept for call-site compatibility.)"""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    surr_seeds = np.random.SeedSequence(20260715).generate_state(K_SURR).tolist()
    chunks = [c.tolist() for c in np.array_split(np.array(surr_seeds), N_WORKERS)]
    rows = []
    for sysname, group, nsub in IAAFT_CASES:
        spec = S.SYSTEM_SPECS[sysname]
        m, tau, r = spec["m"], spec["tau"], spec["r"]
        groups = S.load_system(sysname)
        if group not in groups:
            continue
        arr = groups[group]
        sub_rng = np.random.default_rng(0)  # deterministic, per-case subsample selection
        if arr.shape[0] > nsub:
            arr = arr[sub_rng.choice(arr.shape[0], nsub, replace=False)]
        real_cw, real_mean, real_ent = ensemble_cw(arr, m, tau, r)
        pairs = []
        with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as ex:
            futs = [ex.submit(_iaaft_chunk, arr, m, tau, r, ch) for ch in chunks]
            for fut in futs:
                pairs.extend(fut.result())
        surr_cw = np.array([pr[0] for pr in pairs])
        surr_mean = [pr[1] for pr in pairs]
        z = (real_cw - surr_cw.mean()) / (surr_cw.std() + 1e-12)
        n_extreme = int(np.sum(np.abs(surr_cw - surr_cw.mean()) >= abs(real_cw - surr_cw.mean())))
        p = (1 + n_extreme) / (K_SURR + 1)   # plus-one Monte-Carlo rank p
        rows.append({
            "label": f"{sysname}:{group}", "system": sysname, "group": group, "n": arr.shape[0],
            "cwmmse_real": round(real_cw, 4), "cwmmse_surr_mean": round(float(surr_cw.mean()), 4),
            "cwmmse_surr_lo": round(float(np.percentile(surr_cw, 2.5)), 4),
            "cwmmse_surr_hi": round(float(np.percentile(surr_cw, 97.5)), 4),
            "mean_real": round(real_mean, 4), "mean_surr": round(float(np.mean(surr_mean)), 4),
            "z": round(float(z), 2), "p_two_sided": round(p, 4),
        })
        print(f"  IAAFT {sysname}:{group:<16} real={real_cw:.3f} surr={surr_cw.mean():.3f}"
              f"[{np.percentile(surr_cw,2.5):.2f},{np.percentile(surr_cw,97.5):.2f}] z={z:.1f} p={p:.4f}", flush=True)
        io.append_row(RESULTS / "surrogate_iaaft.csv", rows[-1], key="label")
    return rows


def run_coupling(rng):
    """Complexity-permutation null for every cached group (raw labels)."""
    rows = []
    import glob
    for npz in sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "data" / "cache" / "*.npz"))):
        sysname = Path(npz).stem
        z = np.load(npz, allow_pickle=True)
        keys = [k for k in z.files if k.endswith("__entropies")]
        for ek in keys:
            group = ek[: -len("__entropies")]
            ent = z[ek]; lab = z[f"{group}__labels_raw"]
            real = ensemble_functionals(ent, lab)["cwmmse"]
            null = np.empty(B_PERM)
            for b in range(B_PERM):
                null[b] = ensemble_functionals(rng.permutation(ent), lab)["cwmmse"]
            p = float((np.abs(null - null.mean()) >= abs(real - null.mean())).mean())
            rows.append({
                "label": f"{sysname}:{group}", "system": sysname, "group": group,
                "cwmmse_real": round(float(real), 4), "null_mean": round(float(null.mean()), 4),
                "null_lo": round(float(np.percentile(null, 2.5)), 4),
                "null_hi": round(float(np.percentile(null, 97.5)), 4),
                "coupling": round(float(real - null.mean()), 4), "p_two_sided": round(p, 4),
            })
            io.append_row(RESULTS / "surrogate_coupling.csv", rows[-1], key="label")
    return rows


_PRETTY = {"gulf_stream": "Gulf Stream", "sargasso": "Sargasso", "NORM": "ECG NORM",
           "MI": "ECG MI", "Rossler chaotic": "Rössler chaotic", "plate boundary": "GNSS boundary",
           "EP": "EP cyclones"}


def _label(group):
    return _PRETTY.get(str(group), str(group).replace("_", " "))


def figure(iaaft_rows, coupling_rows):
    from matplotlib.lines import Line2D
    ps.apply()
    c_surr, c_null = ps.viridis_discrete(2)
    fig, axes = plt.subplots(1, 2, figsize=ps.figsize("full", 0.52))
    ax = axes[0]
    y = np.arange(len(iaaft_rows))
    ax.hlines(y, [r["cwmmse_surr_lo"] for r in iaaft_rows], [r["cwmmse_surr_hi"] for r in iaaft_rows],
              color=c_surr, lw=5, alpha=0.45)
    ax.plot([r["cwmmse_surr_mean"] for r in iaaft_rows], y, "o", color=c_surr, ms=4.5,
            markeredgecolor="0.25", markeredgewidth=0.4)
    ax.plot([r["cwmmse_real"] for r in iaaft_rows], y, "D", color=ps.ACCENT, ms=6,
            markeredgecolor="white", markeredgewidth=0.6)
    ax.set_yticks(y); ax.set_yticklabels([_label(r["group"]) for r in iaaft_rows])
    ax.set_xscale("log"); ax.set_xlabel("CWMMSE (log scale)")
    ax.margins(y=0.12)
    ps.panel_title(ax, "a", "Spectrum-matched (IAAFT) null")
    ax = axes[1]
    feat = [r for r in coupling_rows if r["label"] in
            ("chaos:Lorenz chaotic", "drifters:sargasso", "drifters:gulf_stream", "ecg:NORM",
             "ecg:MI", "cyclones:EP", "gnss:plate boundary")]
    yy = np.arange(len(feat))
    ax.hlines(yy, [r["null_lo"] for r in feat], [r["null_hi"] for r in feat], color=c_null, lw=5, alpha=0.45)
    ax.plot([r["null_mean"] for r in feat], yy, "o", color=c_null, ms=4.5,
            markeredgecolor="0.25", markeredgewidth=0.4)
    ax.plot([r["cwmmse_real"] for r in feat], yy, "D", color=ps.ACCENT, ms=6,
            markeredgecolor="white", markeredgewidth=0.6)
    ax.set_yticks(yy); ax.set_yticklabels([_label(r["group"]) for r in feat])
    ax.set_xlabel("CWMMSE"); ax.margins(y=0.12)
    ps.panel_title(ax, "b", "Complexity-permutation null")
    handles = [Line2D([0], [0], marker="D", color=ps.ACCENT, ls="", ms=6, markeredgecolor="white",
                      markeredgewidth=0.6, label="real ensemble"),
               Line2D([0], [0], color=c_surr, lw=5, alpha=0.6, label="IAAFT surrogate 95%"),
               Line2D([0], [0], color=c_null, lw=5, alpha=0.6, label="permutation null 95%")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8)
    ps.save_figure(fig, "surrogate_tests", IMG)


def figure_only():
    """Rebuild images/surrogate_tests.png from cached CSVs (no IAAFT recompute)."""
    import csv

    def _read(p):
        with open(p) as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            for k, v in list(r.items()):
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
        return rows
    ps.apply()
    figure(_read(RESULTS / "surrogate_iaaft.csv"), _read(RESULTS / "surrogate_coupling.csv"))


def main():
    RESULTS.mkdir(exist_ok=True); IMG.mkdir(exist_ok=True)
    print("IAAFT surrogate ensembles:")
    iaaft_rows = run_iaaft()
    print("Complexity-permutation nulls:")
    coupling_rows = run_coupling(np.random.default_rng(0))  # own seed; independent of run_iaaft
    figure(iaaft_rows, coupling_rows)
    print("Wrote surrogate_iaaft.csv, surrogate_coupling.csv, surrogate_tests.png")


if __name__ == "__main__":
    main()
