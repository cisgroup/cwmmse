"""Illustrative 'what the data is' figure for each system.

Renders raw systems (attractors, tracks, orbital elements, sample waveforms) to
the root images/ folder; geographic panels use cartopy with a lon/lat fallback.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cwmmse import plotstyle as ps

IMG = Path(__file__).resolve().parents[1] / "images"
DATA = Path(__file__).resolve().parents[1] / "data"
TURB = DATA / "turbulence"


def _nice_ticks(a, b, n=5):
    raw = (b - a) / n
    nice = np.array([0.05, 0.1, 0.25, 0.5, 1, 2, 2.5, 5, 10, 15, 20, 30])
    step = float(nice[np.argmin(np.abs(nice - raw))]) if raw <= nice[-1] else round(raw / 10) * 10
    start = np.ceil(a / step) * step
    return np.arange(start, b + 1e-9, step)


def _geo_ax(fig, rect, extent):
    """Cartopy GeoAxes with coastline, land, and real axis tick labels.

    Notes
    -----
    Uses axis ticks (Longitude/LatitudeFormatter), not cartopy gridline labels,
    which are clipped by a tight save bbox.
    """
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
        ax = fig.add_subplot(*rect, projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="0.92", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="0.5", zorder=1)
        ax.gridlines(draw_labels=False, linewidth=0.3, color="0.85", alpha=0.6)
        ax.set_xticks(_nice_ticks(extent[0], extent[1]), crs=ccrs.PlateCarree())
        ax.set_yticks(_nice_ticks(extent[2], extent[3]), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelsize=6)
        return ax, ccrs.PlateCarree()
    except Exception:  # noqa: BLE001
        ax = fig.add_subplot(*rect)
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
        ax.set_aspect(1.0 / np.cos(np.radians(np.mean(extent[2:]))))
        return ax, None


def _tx(transform):
    return {"transform": transform} if transform is not None else {}


def fig_chaos():
    from cwmmse.systems import simulate_ensemble
    from matplotlib.colors import Normalize
    cases = [
        ("Lorenz", {"rho": 0.1}, "fixed point", (0, 2)),
        ("Lorenz", {"rho": 28}, "chaotic", (0, 2)),
        ("Lorenz", {"rho": 100}, "periodic", (0, 2)),
        ("Rossler", {"a": 0.2, "b": 0.2, "c": 5.7}, "chaotic", (0, 1)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=ps.figsize("full", 0.34))
    norm = Normalize(-0.15, 1.0)
    sc = None
    for ax, (system, params, regime, (ix, iy)) in zip(axes, cases):
        tr = simulate_ensemble(system, params, n_traj=2, seed=0)[0]
        t = np.linspace(0, 1, tr.shape[0])
        sc = ax.scatter(tr[:, ix], tr[:, iy], c=t, cmap=ps.seq_cmap(), norm=norm, s=2.5, lw=0)
        ax.set_title(f"{system}\n{regime}", fontsize=8)
        ax.set_xlabel("$x$", labelpad=1); ax.set_ylabel("$y$", labelpad=1)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
    ps.panel_letters(axes)
    cb = fig.colorbar(sc, ax=list(axes), orientation="horizontal", fraction=0.05, pad=0.08, aspect=50)
    cb.set_ticks([0, 1]); cb.set_ticklabels(["start", "end"]); cb.set_label("time along trajectory")
    cb.ax.tick_params(labelsize=8)
    ps.save_figure(fig, "system_chaos", IMG)


def fig_turbulence():
    """Sample particle velocity time series: laminar is smooth, turbulent fluctuates."""
    data = {}
    for name in ("laminar", "turbulent"):
        path = TURB / f"data_{name}.npz"
        if path.exists():
            data[name] = np.load(path)["trajectory"].astype(float)
    if not data:
        sample = TURB / "turbulence_sample.npz"
        if sample.exists():
            z = np.load(sample)
            data = {n: z[n].astype(float) for n in ("laminar", "turbulent") if n in z.files}
    if not data:
        return
    rng = np.random.default_rng(1)
    cols = ps.viridis_discrete(6)
    fig, axes = plt.subplots(1, 2, figsize=ps.figsize("full", 0.42), sharey=True)
    for ax, name in zip(axes, ("laminar", "turbulent")):
        traj = data[name]
        idx = rng.choice(traj.shape[0], size=min(500, traj.shape[0]), replace=False)
        spd = np.linalg.norm(traj[idx][:, :, 1:3], axis=2).mean(axis=1)
        pick = idx[np.argsort(spd)[-6:]]
        for j, k in enumerate(pick):
            ax.plot(np.arange(traj.shape[1]), traj[k][:, 1], color=cols[j], lw=0.9, alpha=0.9)
        ax.set_title(name); ax.set_xlabel("time step")
    axes[0].set_ylabel("velocity component $u$ (a.u.)")
    ps.panel_letters(axes)
    ps.save_figure(fig, "system_turbulence", IMG)


def fig_drifters():
    from cwmmse.drifters import load_drifter_csv
    cols = ps.viridis_discrete(2)
    dfs = {}
    for name in ("gulf_stream", "sargasso"):
        full = DATA / "drifters" / f"{name}_full.csv"
        path = full if full.exists() else DATA / "drifters" / f"{name}.csv"
        if path.exists():
            dfs[name] = load_drifter_csv(path)
    if not dfs:
        return
    lon = np.concatenate([d["longitude"].to_numpy() for d in dfs.values()])
    lat = np.concatenate([d["latitude"].to_numpy() for d in dfs.values()])
    mx = 0.15 * (lon.max() - lon.min()) + 2
    my = 0.15 * (lat.max() - lat.min()) + 2
    extent = [lon.min() - mx, lon.max() + mx, lat.min() - my, lat.max() + my]
    fig = plt.figure(figsize=ps.figsize("col", 0.95))
    ax, tr = _geo_ax(fig, (1, 1, 1), extent)
    for name, col in zip(("gulf_stream", "sargasso"), cols):
        if name not in dfs:
            continue
        for _, g in dfs[name].groupby("ID"):
            ax.plot(g["longitude"].to_numpy(), g["latitude"].to_numpy(),
                    color=col, lw=0.6, alpha=0.75, **_tx(tr))
        ax.plot([], [], color=col, lw=1.8, label=name.replace("_", " "))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=7)
    ax.set_title("Ocean drifters: Gulf Stream and Sargasso Sea regions")
    ps.save_figure(fig, "system_drifters", IMG)


def fig_cyclones():
    from cwmmse.cyclones import load_ibtracs
    basins = {"North Atlantic": ("NA", [-100, -20, 5, 50]),
              "East Pacific": ("EP", [-160, -80, 0, 45]),
              "West Pacific": ("WP", [100, 180, 0, 45])}
    rng = np.random.default_rng(0)
    with matplotlib.rc_context({"figure.constrained_layout.use": False}):
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            proj = ccrs.PlateCarree()
            fig, axes = plt.subplots(1, 3, figsize=ps.figsize("full", 0.42),
                                     subplot_kw={"projection": proj})
            geo = True
        except Exception:  # noqa: BLE001
            fig, axes = plt.subplots(1, 3, figsize=ps.figsize("full", 0.42))
            proj, geo = None, False
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.18, wspace=0.16)
    for i, (ax, (title, (basin, extent))) in enumerate(zip(axes, basins.items())):
        if geo:
            from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
            ax.set_extent(extent, crs=proj)
            ax.add_feature(cfeature.LAND, facecolor="0.92", zorder=0)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="0.5", zorder=1)
            ax.gridlines(draw_labels=False, linewidth=0.3, color="0.85", alpha=0.6)
            ax.set_xticks(np.arange(extent[0], extent[1] + 1, 20), crs=proj)
            ax.set_yticks(np.arange(extent[2], extent[3] + 1, 15), crs=proj)
            ax.xaxis.set_major_formatter(LongitudeFormatter())
            ax.yaxis.set_major_formatter(LatitudeFormatter())
            ax.tick_params(labelsize=6)
            ax.set_aspect("auto")
            ax.set_box_aspect(1)
        else:
            ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:]); ax.set_box_aspect(1)
        path = DATA / "cyclones" / f"ibtracs.{basin}.csv"
        if path.exists():
            df = load_ibtracs(path)
            sids = df["sid"].unique()
            pick = rng.choice(sids, size=min(80, len(sids)), replace=False)
            for sid in pick:
                g = df[df["sid"] == sid]
                ax.plot(g["lon"].to_numpy(), g["lat"].to_numpy(), color=ps.seq_cmap()(0.45),
                        lw=0.4, alpha=0.5, **(_tx(proj) if geo else {}))
        ax.set_title(f"({chr(97 + i)}) {title}", fontsize=8)
    ps.save_figure(fig, "system_cyclones", IMG)


def fig_starlight():
    """Sample variable-star light curves, three per expert class."""
    path = DATA / "starlight" / "starlight.npz"
    if not path.exists():
        return
    z = np.load(path)
    names = ["Cepheid", "Eclipsing binary", "RR Lyrae"]
    rng = np.random.default_rng(1)
    cols = ps.viridis_discrete(3)
    fig, axes = plt.subplots(1, 3, figsize=ps.figsize("full", 0.32), sharey=True)
    for ax, name, c in zip(axes, names, cols):
        if name not in z.files:
            continue
        arr = z[name]
        for k in rng.choice(len(arr), size=min(3, len(arr)), replace=False):
            ax.plot(arr[k], color=c, lw=1.0, alpha=0.85)
        ax.set_title(name, fontsize=8); ax.set_xlabel("phase sample")
    axes[0].set_ylabel("normalised brightness")
    ps.panel_letters(axes)
    ps.save_figure(fig, "system_starlight", IMG)


def fig_gaitndd():
    """Sample left-foot ground-reaction-force traces, one record per group."""
    path = DATA / "gaitndd" / "gaitndd_segments.npz"
    if not path.exists():
        return
    z = np.load(path)
    names = ["control", "Parkinson", "Huntington", "ALS"]
    rng = np.random.default_rng(2)
    cols = [ps.seq_cmap()(x) for x in np.linspace(0.12, 0.78, 4)]
    fig, axes = plt.subplots(1, 4, figsize=ps.figsize("full", 0.30), sharey=True)
    for ax, name, c in zip(axes, names, cols):
        if name not in z.files:
            continue
        seg = z[name][rng.integers(len(z[name]))]
        t = np.arange(900) / 300.0
        ax.plot(t, seg[:900, 0], color=c, lw=1.0)
        ax.set_title(name, fontsize=8); ax.set_xlabel("time (s)")
    axes[0].set_ylabel("normalised left-foot force")
    ps.panel_letters(axes)
    ps.save_figure(fig, "system_gaitndd", IMG)


def fig_gnss():
    """Sample GNSS displacement series (E/N/U) for one interior and one boundary station."""
    path = DATA / "gnss" / "gnss_segments.npz"
    if not path.exists():
        return
    z = np.load(path)
    names = ["plate interior", "plate boundary"]
    rng = np.random.default_rng(3)
    cols = ps.viridis_discrete(3)
    fig, axes = plt.subplots(1, 2, figsize=ps.figsize("full", 0.34), sharey=True)
    handles = []
    for j, (ax, name) in enumerate(zip(axes, names)):
        if name not in z.files:
            continue
        seg = z[name][rng.integers(len(z[name]))]
        seg = (seg - seg[0]) * 1000.0
        for ci, (ch, col) in enumerate(zip(["E", "N", "U"], cols)):
            ln, = ax.plot(seg[:, ci], color=col, lw=0.9, label=ch)
            if j == 0:
                handles.append(ln)
        ax.set_title(name, fontsize=8); ax.set_xlabel("days since window start")
    axes[0].set_ylabel("displacement (mm)")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False)
    ps.panel_letters(axes)
    ps.save_figure(fig, "system_gnss", IMG)


def fig_ais():
    from cwmmse.ais import load_ais_csv
    path = DATA / "ais" / "ais_subset.csv.gz"
    if not path.exists():
        return
    df = load_ais_csv(path)
    groups = {"cargo/tanker": ["cargo", "tanker"], "fishing/towing": ["fishing", "towing"]}
    lon0, lon1 = df["lon"].quantile(0.01), df["lon"].quantile(0.99)
    lat0, lat1 = df["lat"].quantile(0.01), df["lat"].quantile(0.99)
    cols = ps.viridis_discrete(2)
    fig = plt.figure(figsize=ps.figsize("col", 0.9))
    ax, tr = _geo_ax(fig, (1, 1, 1), [lon0, lon1, lat0, lat1])
    for (label, cats), col in zip(groups.items(), cols):
        sub = df[df["category"].isin(cats)]
        for _, g in sub.groupby("id"):
            ax.plot(g["lon"].to_numpy(), g["lat"].to_numpy(), color=col, lw=0.4, alpha=0.5, **_tx(tr))
        ax.plot([], [], color=col, lw=1.5, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=7)
    ax.set_title("Maritime traffic: lane-following and manoeuvring vessels")
    ps.save_figure(fig, "system_ais", IMG)


def fig_orbits():
    from cwmmse.orbits import parse_tle
    from sgp4.api import Satrec
    groups = {"starlink": "Starlink", "fengyun-1c-debris": "Fengyun-1C debris",
              "cosmos-2251-debris": "Cosmos-2251 debris"}
    cols = ps.viridis_discrete(3)
    marks = ["o", "s", "^"]
    fig, ax = plt.subplots(figsize=ps.figsize("full", 0.42))
    rng = np.random.default_rng(0)
    for (stem, label), col, mk in zip(groups.items(), cols, marks):
        path = DATA / "orbits" / f"{stem}.tle"
        if not path.exists():
            continue
        tles = parse_tle(path)
        if len(tles) > 200:
            tles = [tles[i] for i in rng.choice(len(tles), 200, replace=False)]
        inc, raan = [], []
        for _, l1, l2 in tles:
            try:
                s = Satrec.twoline2rv(l1, l2)
                inc.append(np.degrees(s.inclo)); raan.append(np.degrees(s.nodeo))
            except Exception:  # noqa: BLE001
                continue
        ax.scatter(raan, inc, s=12, color=col, alpha=0.75, marker=mk,
                   edgecolor="white", linewidth=0.3, label=label)
    ax.set_xlabel("right ascension of ascending node (deg)")
    ax.set_ylabel("inclination (deg)")
    ax.set_title("Orbital ensembles: a constellation and two debris clouds")
    ax.set_ylim(40, 105)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3,
              columnspacing=1.0, markerscale=1.6)
    ps.save_figure(fig, "system_orbits", IMG)


def fig_ecg():
    cache = DATA / "physionet" / "ecg_segments.npz"
    if not cache.exists():
        return
    z = np.load(cache)
    leads = ["I", "II", "V2"]
    fig, axes = plt.subplots(3, 2, figsize=ps.figsize("full", 0.62), sharex=True, sharey="row")
    fs, secs = 100, 4
    cols = ps.viridis_discrete(2)
    for col_i, cohort in enumerate(("NORM", "MI")):
        seg = z[f"{cohort}_segments"][0]
        t = np.arange(secs * fs) / fs
        for row in range(3):
            ax = axes[row, col_i]
            ax.plot(t, seg[: secs * fs, row], color=cols[col_i], lw=0.8)
            if col_i == 0:
                ax.set_ylabel(f"lead {leads[row]}")
            if row == 0:
                ax.set_title("healthy (NORM)" if cohort == "NORM" else "infarction (MI)")
            if row == 2:
                ax.set_xlabel("time (s)")
    ps.save_figure(fig, "system_ecg", IMG)


def fig_seismic():
    from cwmmse.seismic import load_waveform_npz
    path = DATA / "seismic" / "tohoku_anmo.npz"
    if not path.exists():
        return
    from matplotlib.patches import Patch
    wf = load_waveform_npz(path)
    data, sr, off = wf["data"], wf["sampling_rate"], wf["origin_offset_s"]
    t = (np.arange(data.shape[0]) / sr - off) / 60.0
    comps = ["Z", "N", "E"]
    bands = ps.viridis_discrete(3)
    fig, axes = plt.subplots(3, 1, figsize=ps.figsize("col", 1.1), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(t, data[:, i] - data[:, i].mean(), color="0.2", lw=0.3)
        ax.set_ylabel(f"{comps[i]} (counts)")
        ax.axvspan(t.min(), 12, color=bands[0], alpha=0.25)
        ax.axvspan(12, 72, color=bands[1], alpha=0.25)
        ax.axvspan(72, t.max(), color=bands[2], alpha=0.25)
        ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    leg = [Patch(facecolor=bands[0], alpha=0.55, label="before"),
           Patch(facecolor=bands[1], alpha=0.55, label="during"),
           Patch(facecolor=bands[2], alpha=0.55, label="after")]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    axes[-1].set_xlabel("time since origin (min)")
    ps.save_figure(fig, "system_seismic", IMG)


FIGS = [fig_chaos, fig_turbulence, fig_drifters, fig_cyclones, fig_ais,
        fig_orbits, fig_ecg, fig_seismic, fig_starlight, fig_gaitndd, fig_gnss]


def main():
    ps.apply()
    IMG.mkdir(exist_ok=True)
    for f in FIGS:
        try:
            f()
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"FAILED {f.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
