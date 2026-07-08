"""ESM figures: all-systems results overview and the raw/scale/shape distance comparison."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cwmmse import plotstyle as ps

IMG = Path(__file__).resolve().parents[1] / "images"
RES = Path(__file__).resolve().parents[1] / "results"

SYS_ORDER = ["chaos", "turbulence", "drifters", "cyclones", "ais", "orbits", "ecg", "seismic",
             "starlight", "gaitndd", "gnss"]
SYS_TITLE = {"chaos": "Chaos (Lorenz/Rossler)", "turbulence": "Turbulence", "drifters": "Ocean drifters",
             "cyclones": "Cyclones", "ais": "Maritime AIS", "orbits": "Orbits/debris",
             "ecg": "ECG cohorts", "seismic": "Seismic (Tohoku)", "starlight": "Variable stars",
             "gaitndd": "Gait (neurodeg.)", "gnss": "Crustal motion (GNSS)"}


def _short(g):
    g = str(g)
    g = g.replace("Lorenz ", "L:").replace("Rossler ", "R:").replace(" (noise)", "").replace(" (waves)", "")
    g = g.replace(" (coda)", "").replace("breeding/foraging", "forage").replace("migration onset", "migrate")
    g = g.replace("Fengyun-1C debris", "Fengyun").replace("Cosmos-2251 debris", "Cosmos")
    g = g.replace("gulf_stream", "Gulf").replace("sargasso", "Sargasso").replace("cargo/tanker", "cargo")
    g = g.replace("fishing/towing", "fishing")
    g = g.replace("Eclipsing binary", "EB").replace("RR Lyrae", "RRL")
    g = g.replace("plate interior", "interior").replace("plate boundary", "boundary")
    g = g.replace("Huntington", "HD").replace("Parkinson", "PD")
    return g


def all_systems():
    df = pd.read_csv(RES / "master_results.csv")
    df = df[(df["distance"] == "raw") & (df["group"].notna())]
    fig, axes = plt.subplots(4, 3, figsize=ps.figsize("full", 1.35))
    for ax in axes.ravel()[len(SYS_ORDER):]:
        ax.axis("off")
    for i, (ax, sysname) in enumerate(zip(axes.ravel(), SYS_ORDER)):
        d = df[df["system"] == sysname]
        vals = pd.to_numeric(d["cwmmse"], errors="coerce").to_numpy()
        lo = pd.to_numeric(d["cwmmse_lo"], errors="coerce").to_numpy()
        hi = pd.to_numeric(d["cwmmse_hi"], errors="coerce").to_numpy()
        x = np.arange(len(d))
        ax.bar(x, vals, color=ps.viridis_discrete(len(d)), edgecolor="0.25", linewidth=0.4)
        top = float(np.nanmax(vals)) * 1.45 if np.isfinite(vals).any() else 1.0
        if np.isfinite(lo).any():
            yerr = np.vstack([np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)])
            yerr = np.nan_to_num(yerr)
            ax.errorbar(x, vals, yerr=yerr, fmt="none", ecolor="0.35", lw=0.7, capsize=2)
        ax.set_ylim(0, max(top, 1e-3))
        ax.set_xticks(x)
        ax.set_xticklabels([_short(g) for g in d["group"]], rotation=30, ha="right", fontsize=7)
        ps.panel_title(ax, chr(ord("a") + i), SYS_TITLE[sysname], pad=4)
    fig.supylabel("CWMMSE")
    ps.save_figure(fig, "esm_all_systems", IMG)


def distance_comparison():
    df = pd.read_csv(RES / "complexity_plane.csv")
    feat = ["drifters:gulf_stream", "drifters:sargasso", "ecg:NORM", "ecg:MI",
            "orbits:Fengyun-1C debris", "cyclones:EP", "gnss:plate boundary", "gaitndd:ALS"]
    d = df[df["label"].isin(feat)].set_index("label").loc[[f for f in feat if f in set(df["label"])]]
    x = np.arange(len(d)); w = 0.26
    cols = ps.viridis_discrete(3)
    sysname = {"drifters": "drifters", "ecg": "ECG", "orbits": "orbits", "cyclones": "cyclones",
               "gnss": "GNSS", "gaitndd": "gait"}
    fig, ax = plt.subplots(figsize=ps.figsize("full", 0.46))
    ax.bar(x - w, d["cwmmse_raw"], w, color=cols[0], edgecolor="0.25", linewidth=0.4, label="raw")
    ax.bar(x, d["cwmmse_scale"], w, color=cols[1], edgecolor="0.25", linewidth=0.4,
           label="scale (unit/length invariant)")
    ax.bar(x + w, d["cwmmse_shape"], w, color=cols[2], edgecolor="0.25", linewidth=0.4,
           label="shape (amplitude free)")
    labs = [sysname.get(l.split(":", 1)[0], l.split(":")[0]) + "\n" + _short(l.split(":", 1)[1])
            for l in d.index]
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=0)
    ax.set_ylabel("CWMMSE")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False)
    fy = [i for i, l in enumerate(d.index) if l.startswith("orbits:")]
    if fy:
        ax.text(fy[0], ax.get_ylim()[1] * 0.02, r"$\approx 0$", ha="center", va="bottom",
                fontsize=7, color="0.4")
    ps.save_figure(fig, "esm_distance", IMG)


def main():
    ps.apply()
    IMG.mkdir(exist_ok=True)
    all_systems()
    distance_comparison()


if __name__ == "__main__":
    main()
