"""Main-text figures (validation, decomposition, complexity plane) from the analyse_all outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cwmmse import plotstyle as ps
from cwmmse.weighting import ensemble_functionals

IMG = Path(__file__).resolve().parents[1] / "images"
RES = Path(__file__).resolve().parents[1] / "results"
CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"


def validation():
    df = pd.read_csv(RES / "master_results.csv")
    d = df[(df["system"] == "chaos") & (df["distance"] == "raw")].copy()
    order = ["Lorenz fixed point", "Lorenz transition", "Lorenz periodic", "Lorenz chaotic",
             "Rossler periodic", "Rossler quasi-periodic", "Rossler chaotic"]
    d["group"] = pd.Categorical(d["group"], order, ordered=True)
    d = d.sort_values("group")
    fig, axes = plt.subplots(1, 2, figsize=ps.figsize("full", 0.46))
    vals = d["cwmmse"].to_numpy()
    lo = d["cwmmse_lo"].to_numpy(); hi = d["cwmmse_hi"].to_numpy()
    ax = axes[0]
    y = np.arange(len(d))
    names = [g.replace("Lorenz ", "L: ").replace("Rossler ", "R: ") for g in d["group"]]
    ax.barh(y, vals, color=ps.seq_fill(vals, 0, vals.max()), edgecolor="0.25", linewidth=0.4)
    xerr = np.vstack([np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)])
    ax.errorbar(vals, y, xerr=xerr, fmt="none", ecolor="0.3", lw=0.8, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("CWMMSE")
    ps.panel_title(ax, "a", "CWMMSE peaks at chaos")
    ax = axes[1]
    sc = ax.scatter(d["mean_mmse"], d["tscsi"], s=30 + 240 * vals / vals.max(),
                    c=vals, cmap=ps.seq_cmap(), edgecolor="0.25", lw=0.5, zorder=3)
    ax.set_xlim(-0.02, d["mean_mmse"].max() * 1.34)
    ax.set_ylim(-0.05, 1.16)
    for _, row in d.iterrows():
        if row["cwmmse"] <= 0.1:
            continue
        name = row["group"].replace("Lorenz ", "Lorenz\n").replace("Rossler ", "Rössler\n")
        right = row["mean_mmse"] > 0.10
        ax.annotate(name, (row["mean_mmse"], row["tscsi"]), fontsize=7,
                    xytext=(-7, -2) if right else (7, 0), textcoords="offset points",
                    ha="right" if right else "left", va="center", annotation_clip=False)
    ax.text(0.045, 0.78, "Rössler:\ndiversity driven", transform=ax.transAxes, fontsize=7,
            ha="left", va="top", style="italic", color="0.4")
    ax.set_xlabel(ps.LBL_SBAR)
    ax.set_ylabel(ps.LBL_HHAT)
    ps.panel_title(ax, "b", "Two routes to high CWMMSE")
    ps.add_colorbar(sc, ax, "CWMMSE")
    ps.save_figure(fig, "validation", IMG)


def _group(cache, name):
    z = np.load(CACHE / cache, allow_pickle=True)
    ent = z[f"{name}__entropies"]; lab = z[f"{name}__labels_raw"]
    f = ensemble_functionals(ent, lab)
    _, counts = np.unique(lab, return_counts=True)
    p = np.sort(counts / counts.sum())[::-1]
    tscsi = f["cluster_entropy"] / np.log(len(ent))
    return ent, p, dict(mean=f["mean_mmse"], tscsi=tscsi, cwmmse=f["cwmmse"], k=len(p))


def decomposition():
    rows = [("drifters.npz", "gulf_stream", "sargasso", "Gulf Stream", "Sargasso", "ocean drifters"),
            ("ecg.npz", "NORM", "MI", "healthy", "MI", "ECG cohorts")]
    fig, axes = plt.subplots(2, 3, figsize=ps.figsize("full", 0.72))
    cols = ps.viridis_discrete(2)
    titles = ["Individual complexity", "Ensemble diversity", "System complexity"]
    for r, (cache, ga, gb, la, lb, rowlab) in enumerate(rows):
        ea, pa, sa = _group(cache, ga)
        eb, pb, sb = _group(cache, gb)
        ax = axes[r, 0]
        parts = ax.violinplot([ea, eb], positions=[0, 1], showmeans=True, widths=0.7)
        for body, c in zip(parts["bodies"], cols):
            body.set_facecolor(c); body.set_alpha(0.65)
        for key in ("cmeans", "cbars", "cmins", "cmaxes"):
            if key in parts:
                parts[key].set_color("0.3")
        ax.set_xticks([0, 1]); ax.set_xticklabels([la, lb], fontsize=8)
        ax.set_ylabel(f"{rowlab}\nper-record $S_i$")
        ax = axes[r, 1]
        ax.plot(np.arange(1, len(pa) + 1) / len(pa), np.cumsum(pa), color=cols[0], lw=1.8,
                label=f"{la}: k={sa['k']}, " + r"$\hat H$" + f"={sa['tscsi']:.2f}")
        ax.plot(np.arange(1, len(pb) + 1) / len(pb), np.cumsum(pb), color=cols[1], lw=1.8,
                label=f"{lb}: k={sb['k']}, " + r"$\hat H$" + f"={sb['tscsi']:.2f}")
        ax.plot([0, 1], [0, 1], color="0.7", lw=0.8, ls=":")
        steep = la if sa["tscsi"] < sb["tscsi"] else lb
        ax.set_xlabel("cluster rank (fraction)"); ax.set_ylabel("cumulative share")
        ax.legend(fontsize=6, loc="lower right")
        ax.text(0.04, 0.93, f"steeper = more redundant\n({steep})", transform=ax.transAxes,
                fontsize=6, va="top", style="italic", color="0.35")
        ax = axes[r, 2]
        xq = np.arange(3); w = 0.36
        ax.bar(xq - w / 2, [sa["mean"], sa["tscsi"], sa["cwmmse"]], w, color=cols[0], label=la)
        ax.bar(xq + w / 2, [sb["mean"], sb["tscsi"], sb["cwmmse"]], w, color=cols[1], label=lb)
        ax.set_xticks(xq); ax.set_xticklabels([r"$\bar S$", r"$\hat H$", "CWMMSE"], fontsize=8)
        ax.set_ylim(0, max(sa["cwmmse"], sb["cwmmse"]) * 1.30)
        note = ("complexity rank reverses:\nlower $\\bar S$ group, higher CWMMSE" if r == 0
                else "equal $\\bar S$:\ndiversity sets CWMMSE")
        ax.text(0.97, 0.95, note, transform=ax.transAxes, fontsize=6.5, va="top", ha="right",
                style="italic", color="0.30")
    ps.panel_titles(axes[0], titles)
    ps.panel_letters(axes[1], start=3)
    ps.save_figure(fig, "decomposition", IMG)


DOMAIN_MARKERS = {"chaos": "o", "fluids": "s", "ocean": "^", "atmosphere": "D", "ecology": "8",
                  "maritime": "P", "astronautics": "X", "physiology": "*", "geophysics": "v",
                  "astronomy": "<", "gait": ">", "geodesy": "h"}


def complexity_plane():
    df = pd.read_csv(RES / "complexity_plane.csv")
    fig, ax = plt.subplots(figsize=ps.figsize("full", 0.66))
    vmax = df["cwmmse_raw"].max()
    norm = ps.seq_norm(0, vmax)
    guide = dict(fontsize=7, style="italic", color="0.6", alpha=0.9, zorder=0)
    ax.text(0.97, 1.13, "high in both", ha="right", **guide)
    ax.text(0.02, 1.13, "diverse, individually simple", ha="left", **guide)
    ax.text(0.97, -0.06, "complex but redundant", ha="right", **guide)
    from matplotlib.lines import Line2D
    doms = sorted(df["domain"].unique())
    for dom in doms:
        sub = df[df["domain"] == dom]
        ax.scatter(sub["mean_mmse"], sub["tscsi_raw"], c=sub["cwmmse_raw"], cmap=ps.seq_cmap(),
                   norm=norm, marker=DOMAIN_MARKERS.get(dom, "o"), s=85, edgecolor="0.2",
                   lw=0.5, zorder=3)
    off = {"chaos:Lorenz chaotic": (10, -13, "left"), "ecg:NORM": (-8, 9, "right"),
           "ecg:MI": (8, 1, "left"), "drifters:gulf_stream": (1, -13, "center"),
           "drifters:sargasso": (8, 7, "left"), "orbits:Fengyun-1C debris": (11, -7, "left"),
           "seismic:before (noise)": (-9, 7, "right"), "turbulence:turbulent": (-8, 7, "right"),
           "gnss:plate boundary": (-9, -9, "right"), "starlight:Eclipsing binary": (12, 9, "left"),
           "gaitndd:ALS": (12, 1, "left")}
    short = {"chaos:Lorenz chaotic": "Lorenz chaos", "ecg:NORM": "ECG healthy", "ecg:MI": "ECG MI",
             "drifters:gulf_stream": "Gulf Stream", "drifters:sargasso": "Sargasso",
             "orbits:Fengyun-1C debris": "debris", "seismic:before (noise)": "seismic pre",
             "turbulence:turbulent": "turbulent", "gnss:plate boundary": "GNSS boundary",
             "starlight:Eclipsing binary": "variable stars", "gaitndd:ALS": "gait (ALS)"}
    for _, row in df.iterrows():
        if row["label"] in off:
            dx, dy, ha = off[row["label"]]
            ax.annotate(short[row["label"]], (row["mean_mmse"], row["tscsi_raw"]), fontsize=7,
                        xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="0.55", lw=0.4, shrinkA=1, shrinkB=3))
    ax.set_xlim(-0.04, df["mean_mmse"].max() * 1.12)
    ax.set_ylim(-0.10, 1.18)
    ax.set_xlabel(ps.LBL_SBAR)
    ax.set_ylabel(ps.LBL_HHAT)
    ax.set_title("System complexity across eleven domains", fontsize=10, pad=8)
    sm = plt.cm.ScalarMappable(cmap=ps.seq_cmap(), norm=norm); sm.set_array([])
    ps.add_colorbar(sm, ax, "CWMMSE")
    proxies = [Line2D([0], [0], marker=DOMAIN_MARKERS.get(dom, "o"), linestyle="none",
                      markerfacecolor="0.65", markeredgecolor="0.2", markeredgewidth=0.5,
                      markersize=7, label=dom) for dom in doms]
    ax.legend(handles=proxies, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=6,
              title="domain (marker shape)", handletextpad=0.2, columnspacing=1.0)
    ps.save_figure(fig, "complexity_plane", IMG)


def main():
    ps.apply()
    IMG.mkdir(exist_ok=True)
    validation()
    decomposition()
    complexity_plane()


if __name__ == "__main__":
    main()
