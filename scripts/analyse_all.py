"""CWMMSE functional family for every system under raw, scale, and shape clustering distances.

Adds bootstrap CIs, Miller-Madow bias correction, and contrast sign-probabilities;
writes master_results.csv, complexity_plane.csv, and contrasts.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from cwmmse import io_results as io
from cwmmse import segments as S
from cwmmse.clustering import trajectory_distance_matrix
from cwmmse.entropy import mv_sample_entropy
from cwmmse.weighting import ensemble_functionals

RESULTS = Path(__file__).resolve().parents[1] / "results"
CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
FIG_DIST = {"drifters", "ecg", "orbits"}
MODES = ("raw", "scale", "shape")
BOOT_MODES = {"raw", "scale"}

CONTRASTS = [
    ("drifters", "sargasso", "gulf_stream", "Sargasso > Gulf Stream"),
    ("ecg", "NORM", "MI", "healthy > infarction"),
    ("orbits", "Fengyun-1C debris", "Starlink", "debris > constellation"),
    ("seismic", "before (noise)", "during (waves)", "pre-event > wave train"),
    ("gnss", "plate boundary", "plate interior", "boundary > interior"),
    ("starlight", "Eclipsing binary", "Cepheid", "eclipsing binary > Cepheid"),
    ("gaitndd", "ALS", "control", "ALS > control"),
]


def cluster(dist, mode):
    n = dist.shape[0]
    if n < 2 or dist.max() == 0:
        return np.ones(n, dtype=int)
    Z = linkage(squareform(dist, checks=False), method="ward")
    kind, val = mode
    t = val * dist.max() if kind == "frac" else val
    return fcluster(Z, t=t, criterion="distance")


def miller_madow(labels):
    n = len(labels)
    _, counts = np.unique(labels, return_counts=True)
    p = counts / n
    H = float(-(p * np.log(p)).sum())
    return H + (len(counts) - 1) / (2 * n)


def boot_ci(ent, dist, thr, B, rng, frac=0.8):
    """Subsample stability interval by subsampling without replacement (size = frac*n).

    Notes
    -----
    Case resampling with replacement is invalid here: duplicate draws lie at zero
    distance, collapse into one cluster, and distort CWMMSE; subsampling avoids the
    tied-point artefact.
    """
    n = len(ent)
    m = max(3, int(round(frac * n)))
    cw, mn, ts = [], [], []
    for _ in range(B):
        idx = rng.choice(n, size=m, replace=False)
        lab = cluster(dist[np.ix_(idx, idx)], thr)
        f = ensemble_functionals(ent[idx], lab)
        cw.append(f["cwmmse"]); mn.append(f["mean_mmse"])
        ts.append(f["cluster_entropy"] / np.log(m) if m > 1 else 0.0)
    pct = lambda a: (round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4))
    return {"cw": np.array(cw), "cw_ci": pct(cw), "mn_ci": pct(mn), "ts_ci": pct(ts)}


def analyse_group(name, gname, ent, arr, mode_raw, B, rng):
    spec = S.SYSTEM_SPECS[name]
    thr = {"raw": mode_raw, "scale": ("frac", 0.3), "shape": ("frac", 0.3)}
    per, boot, cache = {}, {}, {"entropies": ent}
    for mode in MODES:
        dist = trajectory_distance_matrix(arr, normalise=mode)
        labels = cluster(dist, thr[mode])
        f = ensemble_functionals(ent, labels)
        ts = f["cluster_entropy"] / np.log(len(ent)) if len(ent) > 1 else 0.0
        per[mode] = {**f, "tscsi": ts, "k": int(len(np.unique(labels))),
                     "H_mm": miller_madow(labels)}
        cache[f"labels_{mode}"] = labels
        if name in FIG_DIST and mode in ("raw", "scale"):
            cache[f"dist_{mode}"] = dist
        if mode in BOOT_MODES:
            boot[mode] = boot_ci(ent, dist, thr[mode], B, rng)
    return per, boot, cache


def rows_for(name, gname, ent, per, boot):
    spec = S.SYSTEM_SPECS[name]
    rows = []
    for mode in MODES:
        o = per[mode]
        ci = boot.get(mode)
        rows.append({
            "label": f"{name}:{gname}:{mode}", "system": name, "domain": spec["domain"],
            "group": gname, "distance": mode, "n": len(ent), "k": o["k"],
            "tscsi": round(o["tscsi"], 4), "H": round(o["cluster_entropy"], 4),
            "H_mm": round(o["H_mm"], 4), "mean_mmse": round(o["mean_mmse"], 4),
            "cwmmse": round(o["cwmmse"], 4),
            "cwmmse_lo": ci["cw_ci"][0] if ci else "", "cwmmse_hi": ci["cw_ci"][1] if ci else "",
            "mean_lo": ci["mn_ci"][0] if ci else "", "mean_hi": ci["mn_ci"][1] if ci else "",
            "tscsi_lo": ci["ts_ci"][0] if ci else "", "tscsi_hi": ci["ts_ci"][1] if ci else "",
            "diversity_x_mean": round(o["diversity_x_mean"], 4),
            "cwmmse_normfunc": round(o["cwmmse_normalized"], 4),
        })
    plane = {
        "label": f"{name}:{gname}", "system": name, "domain": spec["domain"], "group": gname,
        "n": len(ent), "mean_mmse": round(per["raw"]["mean_mmse"], 4),
        "tscsi_raw": round(per["raw"]["tscsi"], 4), "cwmmse_raw": round(per["raw"]["cwmmse"], 4),
        "tscsi_scale": round(per["scale"]["tscsi"], 4), "cwmmse_scale": round(per["scale"]["cwmmse"], 4),
        "cwmmse_shape": round(per["shape"]["cwmmse"], 4),
    }
    return rows, plane


def grouped_turbulence(name, rng):
    spec = S.SYSTEM_SPECS[name]
    gs, (m, tau, r) = spec["grouped"], (spec["m"], spec["tau"], spec["r"])
    rows, plane = [], []
    for gname, traj in S.load_system(name).items():
        ng = traj.shape[0] // gs
        sub = traj[: ng * gs].reshape(ng, gs, *traj.shape[1:])
        per = {mode: {"cw": [], "mn": [], "ts": []} for mode in MODES}
        for g in sub:
            ent = np.array([mv_sample_entropy(s, m, tau, r) for s in g])
            for mode in MODES:
                d = trajectory_distance_matrix(g, normalise=mode)
                lab = cluster(d, ("frac", 0.3))
                f = ensemble_functionals(ent, lab)
                per[mode]["cw"].append(f["cwmmse"]); per[mode]["mn"].append(f["mean_mmse"])
                per[mode]["ts"].append(f["cluster_entropy"] / np.log(gs))
        agg = {}
        for mode in MODES:
            cw = np.array(per[mode]["cw"]); mn = np.array(per[mode]["mn"]); ts = np.array(per[mode]["ts"])
            agg[mode] = (cw.mean(), mn.mean(), ts.mean())
            rows.append({
                "label": f"{name}:{gname}:{mode}", "system": name, "domain": spec["domain"],
                "group": gname, "distance": mode, "n": int(ng * gs), "k": "",
                "tscsi": round(float(ts.mean()), 4), "H": "", "H_mm": "",
                "mean_mmse": round(float(mn.mean()), 4), "cwmmse": round(float(cw.mean()), 4),
                "cwmmse_lo": round(float(np.percentile(cw, 2.5)), 4),
                "cwmmse_hi": round(float(np.percentile(cw, 97.5)), 4),
                "mean_lo": "", "mean_hi": "", "tscsi_lo": "", "tscsi_hi": "",
                "diversity_x_mean": "", "cwmmse_normfunc": "",
            })
        plane.append({
            "label": f"{name}:{gname}", "system": name, "domain": spec["domain"], "group": gname,
            "n": int(ng * gs), "mean_mmse": round(agg["raw"][1], 4),
            "tscsi_raw": round(agg["raw"][2], 4), "cwmmse_raw": round(agg["raw"][0], 4),
            "tscsi_scale": round(agg["scale"][2], 4), "cwmmse_scale": round(agg["scale"][0], 4),
            "cwmmse_shape": round(agg["shape"][0], 4),
        })
        print(f"  {name}:{gname:<18} raw={agg['raw'][0]:.3f} scale={agg['scale'][0]:.3f} "
              f"shape={agg['shape'][0]:.3f} (mean over {ng} groups)")
    return rows, plane


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="")
    ap.add_argument("--b", type=int, default=1000)
    ap.add_argument("--fresh", action="store_true",
                    help="remove existing master/complexity/contrasts CSVs and cache npzs first "
                         "(use for a full run so keyed upserts cannot mix in stale rows)")
    args = ap.parse_args()
    systems = args.systems.split(",") if args.systems else list(S.SYSTEM_SPECS)
    rng = np.random.default_rng(0)
    RESULTS.mkdir(exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        for fname in ("master_results.csv", "complexity_plane.csv", "contrasts.csv"):
            (RESULTS / fname).unlink(missing_ok=True)
        for npz in CACHE.glob("*.npz"):
            npz.unlink()
    boot_store = {}
    for name in systems:
        spec = S.SYSTEM_SPECS[name]
        print(f"[{name}] (B={args.b})")
        if spec.get("grouped"):
            rows, planes = grouped_turbulence(name, rng)
            for row in rows:
                io.append_row(RESULTS / "master_results.csv", row, key="label")
            for p in planes:
                io.append_row(RESULTS / "complexity_plane.csv", p, key="label")
            continue
        groups = S.load_system(name)
        if not groups:
            print("  no data, skipped"); continue
        sys_cache, boot_store[name] = {}, {}
        for gname, arr in groups.items():
            m, tau, r = spec["m"], spec["tau"], spec["r"]
            ent = np.array([mv_sample_entropy(s, m, tau, r) for s in arr])
            per, boot, cache = analyse_group(name, gname, ent, arr, spec["threshold"], args.b, rng)
            boot_store[name][gname] = boot
            for k, v in cache.items():
                sys_cache[f"{gname}__{k}"] = v
            rows, plane = rows_for(name, gname, ent, per, boot)
            for row in rows:
                io.append_row(RESULTS / "master_results.csv", row, key="label")
            io.append_row(RESULTS / "complexity_plane.csv", plane, key="label")
            print(f"  {name}:{gname:<20} raw={per['raw']['cwmmse']:.3f}"
                  f"[{boot['raw']['cw_ci'][0]:.2f},{boot['raw']['cw_ci'][1]:.2f}] "
                  f"scale={per['scale']['cwmmse']:.3f} shape={per['shape']['cwmmse']:.3f} "
                  f"(k raw={per['raw']['k']})")
        io.save_arrays(CACHE / f"{name}.npz", **sys_cache)
    for sysname, a, b, desc in CONTRASTS:
        bs = boot_store.get(sysname, {})
        if a not in bs or b not in bs:
            continue
        for mode in ("raw", "scale"):
            if mode not in bs[a] or mode not in bs[b]:
                continue
            ca, cb = bs[a][mode]["cw"], bs[b][mode]["cw"]
            n = min(len(ca), len(cb)); diff = ca[:n] - cb[:n]
            io.append_row(RESULTS / "contrasts.csv", {
                "label": f"{sysname}:{desc}:{mode}", "system": sysname, "contrast": desc,
                "distance": mode, "cwmmse_a": round(float(ca.mean()), 4),
                "cwmmse_b": round(float(cb.mean()), 4), "p_sign": round(float((diff > 0).mean()), 4),
                "diff_lo": round(float(np.percentile(diff, 2.5)), 4),
                "diff_hi": round(float(np.percentile(diff, 97.5)), 4),
            }, key="label")
    print("\nWrote master_results.csv, complexity_plane.csv, contrasts.csv and caches.")


if __name__ == "__main__":
    main()
