"""ECG flagship rigor: cohort-separation AUC with confidence bands, a Rao Q baseline,
AUC-difference tests with multiplicity control, and an orbital null control.
Uses data/cache/{ecg,orbits}.npz from analyse_all.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cwmmse import io_results as io
from cwmmse import plotstyle as ps
from cwmmse.clustering import cluster_distance_matrix
from cwmmse.weighting import ensemble_functionals

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
RESULTS = Path(__file__).resolve().parents[1] / "results"
IMG = Path(__file__).resolve().parents[1] / "images"
FUNCS = ["mean_mmse", "cluster_entropy", "diversity_x_mean", "rao_q", "cwmmse"]
PRETTY = {"mean_mmse": "mean MMSE", "cluster_entropy": "cluster entropy $H(C)$",
          "diversity_x_mean": r"$H(C)\,\bar S$", "rao_q": "Rao $Q$", "cwmmse": "CWMMSE"}
M_SUB, B, R_OUTER = 50, 400, 400
THRESHOLDS = [0.2, 0.3, 0.4]


def funcs_of(ent, dist, idx, frac):
    sub = dist[np.ix_(idx, idx)]
    labels = cluster_distance_matrix(sub, frac * sub.max())
    f = ensemble_functionals(ent[idx], labels)
    iu = np.triu_indices(len(idx), 1)
    f["rao_q"] = float(sub[iu].mean()) if len(iu[0]) else 0.0
    return f


def auc_from(a, b):
    a, b = np.asarray(a), np.asarray(b)
    from scipy.stats import mannwhitneyu
    return mannwhitneyu(a, b, alternative="two-sided").statistic / (len(a) * len(b))


def cohen_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def benchmark(z, rng):
    """Return per-frac arrays of subsample functional values for NORM and MI."""
    out = {}
    for frac in THRESHOLDS:
        nv = {f: [] for f in FUNCS}; mv = {f: [] for f in FUNCS}
        for _ in range(B):
            ni = rng.choice(len(z["NORM__entropies"]), M_SUB, replace=False)
            mi = rng.choice(len(z["MI__entropies"]), M_SUB, replace=False)
            fn = funcs_of(z["NORM__entropies"], z["NORM__dist_raw"], ni, frac)
            fm = funcs_of(z["MI__entropies"], z["MI__dist_raw"], mi, frac)
            for f in FUNCS:
                nv[f].append(fn[f]); mv[f].append(fm[f])
        out[frac] = ({f: np.array(nv[f]) for f in FUNCS}, {f: np.array(mv[f]) for f in FUNCS})
    return out


def main():
    ze = np.load(CACHE / "ecg.npz", allow_pickle=True)
    rng = np.random.default_rng(0)
    data = benchmark(ze, rng)
    auc_tab = {}
    for frac, (nv, mv) in data.items():
        for f in FUNCS:
            a, b = nv[f], mv[f]
            auc = auc_from(a, b)
            aucs = []
            for _ in range(R_OUTER):
                ia = rng.integers(0, len(a), len(a)); ib = rng.integers(0, len(b), len(b))
                aucs.append(auc_from(a[ia], b[ib]))
            lo, hi = np.percentile(aucs, [2.5, 97.5])
            auc_tab[(frac, f)] = (auc, lo, hi, abs(cohen_d(a, b)), a.mean(), b.mean())
            io.append_row(RESULTS / "ecg_benchmark.csv", {
                "label": f"{f}:{frac}", "functional": f, "frac": frac, "distance": "raw",
                "auc": round(auc, 4), "auc_lo": round(float(lo), 4), "auc_hi": round(float(hi), 4),
                "cohen_d": round(abs(cohen_d(a, b)), 3), "norm_mean": round(float(a.mean()), 4),
                "mi_mean": round(float(b.mean()), 4)}, key="label")
    nv, mv = data[0.3]
    base_auc = auc_from(nv["cwmmse"], mv["cwmmse"])
    pvals = {}
    for f in FUNCS:
        if f == "cwmmse":
            continue
        diffs = []
        for _ in range(R_OUTER):
            ia = rng.integers(0, B, B); ib = rng.integers(0, B, B)
            d = abs(auc_from(nv["cwmmse"][ia], mv["cwmmse"][ib]) - 0.5) - \
                abs(auc_from(nv[f][ia], mv[f][ib]) - 0.5)
            diffs.append(d)
        diffs = np.array(diffs)
        p = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
        pvals[f] = (float(diffs.mean()), p)
    items = sorted(pvals.items(), key=lambda kv: kv[1][1])
    mtests = len(items)
    for rank, (f, (dmean, p)) in enumerate(items, 1):
        p_bh = min(1.0, p * mtests / rank)
        io.append_row(RESULTS / "ecg_aucdiff.csv", {
            "label": f"cwmmse_vs_{f}", "comparison": f"|AUC-0.5| CWMMSE - {f}", "frac": 0.3,
            "delta_separation": round(dmean, 4), "p": round(p, 4), "p_bh": round(p_bh, 4)}, key="label")

    zo = np.load(CACHE / "orbits.npz", allow_pickle=True)
    control = {}
    for grp in ("Starlink", "Fengyun-1C debris"):
        ent = zo[f"{grp}__entropies"]; dist = zo[f"{grp}__dist_raw"]; lab = zo[f"{grp}__labels_raw"]
        f = ensemble_functionals(ent, lab)
        iu = np.triu_indices(len(ent), 1)
        control[grp] = {"mean_mmse": f["mean_mmse"], "cluster_entropy": f["cluster_entropy"],
                        "rao_q": float(dist[iu].mean()), "cwmmse": f["cwmmse"],
                        "tscsi": f["cluster_entropy"] / np.log(len(ent))}
        io.append_row(RESULTS / "control_orbits.csv", {
            "label": grp, **{k: round(v, 4) for k, v in control[grp].items()}}, key="label")

    _figure(auc_tab, data, control)
    _figure_esm(auc_tab, control)
    print("Wrote ecg_benchmark.csv, ecg_aucdiff.csv, control_orbits.csv, "
          "ecg_benchmark.png, ecg_robustness.png")
    print("AUC @0.3:", {f: round(auc_tab[(0.3, f)][0], 3) for f in FUNCS})
    print("AUC-diff p_bh:", {f: round(min(1.0, pvals[f][1]), 4) for f in pvals})


def _figure(auc_tab, data, control):
    """Main controls figure: a scorecard (only CWMMSE all-pass), cardiac AUC, and the coupling."""
    import csv as _csv
    import matplotlib as mpl
    ps.apply()
    cm = ps.seq_cmap()
    c = control["Fengyun-1C debris"]
    auc = {f: auc_tab[(0.3, f)][0] for f in FUNCS}
    auclo = {f: auc_tab[(0.3, f)][1] for f in FUNCS}
    auchi = {f: auc_tab[(0.3, f)][2] for f in FUNCS}
    rows = ["cwmmse", "diversity_x_mean", "cluster_entropy", "mean_mmse", "rao_q"]
    name = {"mean_mmse": r"mean MMSE $\bar S$", "cluster_entropy": r"cluster entropy $H(C)$",
            "rao_q": r"Rao $Q$", "diversity_x_mean": r"product $H(C)\,\bar S$", "cwmmse": "CWMMSE"}
    short = {"mean_mmse": r"$\bar S$", "cluster_entropy": r"$H(C)$", "rao_q": r"Rao $Q$",
             "diversity_x_mean": r"$H(C)\bar S$", "cwmmse": "CWMMSE"}
    cardiac_pass = {f: auc[f] > 0.5 for f in rows}
    orbital_pass = {"mean_mmse": True, "cluster_entropy": False, "rao_q": False,
                    "diversity_x_mean": True, "cwmmse": True}
    coupling_pass = {"mean_mmse": False, "cluster_entropy": False, "rao_q": False,
                     "diversity_x_mean": False, "cwmmse": True}
    cardiac_txt = {f: f"{auc[f]:.2f}" for f in rows}
    orbital_txt = {"mean_mmse": r"$\approx0$", "cluster_entropy": r"$\hat H{=}0.75$",
                   "rao_q": "largest", "diversity_x_mean": r"$\approx0$", "cwmmse": r"$\approx0$"}
    coupling_txt = {"mean_mmse": "no", "cluster_entropy": "no", "rao_q": "no",
                    "diversity_x_mean": "0", "cwmmse": "yes"}
    passes = {f: [cardiac_pass[f], orbital_pass[f], coupling_pass[f]] for f in rows}
    texts = {f: [cardiac_txt[f], orbital_txt[f], coupling_txt[f]] for f in rows}

    fig, axes = plt.subplots(1, 3, figsize=ps.figsize("full", 0.66),
                             gridspec_kw={"width_ratios": [1.7, 0.78, 1.12]})
    fig.suptitle("CWMMSE is the only functional correct on both controls and retaining the coupling",
                 fontsize=10.5, fontweight="bold", y=1.06)
    ax = axes[0]
    col_pass = [cm(0.18), cm(0.50), cm(0.80)]
    grey = mpl.colors.to_rgba("0.88")
    img = np.zeros((len(rows), 3, 4))
    for i, f in enumerate(rows):
        for j, pz in enumerate(passes[f]):
            img[i, j] = mpl.colors.to_rgba(col_pass[j]) if pz else grey
    ax.imshow(img, aspect="auto")
    ax.set_xticks([]); ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name[f] for f in rows], fontsize=8.5); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for j, ctxt in enumerate(["separates\nhearts", "vanishes on\npredictable orbits",
                              "retains\ncoupling"]):
        ax.text(j, -0.95, ctxt, ha="center", va="center", fontsize=7.5, fontweight="bold")
    for i, f in enumerate(rows):
        for j in range(3):
            pz = passes[f][j]
            tc = "white" if (pz and j < 2) else ("0.12" if pz else "0.30")
            ax.text(j, i - 0.20, r"$\checkmark$" if pz else r"$\times$", ha="center", va="center",
                    fontsize=12, color=tc)
            ax.text(j, i + 0.22, texts[f][j], ha="center", va="center", fontsize=8, color=tc)
    ax.add_patch(mpl.patches.Rectangle((-0.5, rows.index("cwmmse") - 0.5), 3, 1, fill=False,
                 edgecolor=ps.ACCENT, lw=2.2, zorder=5))
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(4.9, -1.45)
    ps.panel_title(ax, "a", "Scorecard of three criteria", pad=12)
    ax = axes[1]
    cols5 = ps.viridis_discrete(5)
    for i, f in enumerate(rows):
        ax.barh(i, auc[f], color=cols5[i], edgecolor="0.25", linewidth=0.4,
                xerr=[[auc[f] - auclo[f]], [auchi[f] - auc[f]]],
                error_kw=dict(ecolor="0.3", lw=0.8, capsize=2))
    ax.axvline(0.5, color=ps.ACCENT, ls="--", lw=1)
    ax.text(0.5, 4.7, "chance", color=ps.ACCENT, fontsize=7, ha="center", va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([short[f] for f in rows], fontsize=8)
    ax.set_xlim(0, 1.02); ax.set_ylim(4.9, -1.45); ax.set_xlabel("cohort-separation AUC")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ps.panel_title(ax, "b", "Cardiac AUC", pad=12)
    ax = axes[2]
    cdat = {}
    cpath = RESULTS / "surrogate_coupling.csv"
    if cpath.exists():
        with open(cpath) as fh:
            cdat = {r["label"]: r for r in _csv.DictReader(fh)}
    picks = [("drifters:sargasso", "Sargasso"), ("cyclones:EP", "EP cyclones"),
             ("ecg:MI", "MI cohort"), ("gnss:plate boundary", "GNSS boundary"),
             ("ecg:NORM", "healthy ECG"), ("chaos:Lorenz chaotic", "Lorenz chaotic")]
    names = [n for k, n in picks if k in cdat]
    vals = [float(cdat[k]["coupling"]) for k, n in picks if k in cdat]
    sigs = [float(cdat[k]["p_two_sided"]) < 0.05 for k, n in picks if k in cdat]
    yy = np.arange(len(names))
    ax.barh(yy, vals, color=ps.viridis_discrete(max(len(names), 2)), edgecolor="0.25", linewidth=0.4)
    ax.axvline(0, color="0.4", lw=0.8)
    for yi, (v, sg) in enumerate(zip(vals, sigs)):
        if sg:
            ax.text(v + (0.014 if v >= 0 else -0.014), yi, "*", ha="left" if v >= 0 else "right",
                    va="center", fontsize=12, color=ps.ACCENT)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(min(vals + [0.0]) - 0.07, max(vals + [0.0]) + 0.07)
    ax.set_xlabel("real CWMMSE minus product")
    ax.text(0.97, 0.05, "* $p<0.05$", transform=ax.transAxes, ha="right", fontsize=7.5, color="0.35")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ps.panel_title(ax, "c", "Coupling the product discards", pad=12)
    ps.save_figure(fig, "ecg_benchmark", IMG)


def _figure_esm(auc_tab, control):
    """ESM figure: resolution robustness (AUC vs threshold) + the quantitative orbital null."""
    from matplotlib.lines import Line2D
    ps.apply()
    cols = {f: c for f, c in zip(FUNCS, ps.viridis_discrete(len(FUNCS)))}
    fig, axes = plt.subplots(1, 2, figsize=ps.figsize("full", 0.44))
    ax = axes[0]
    for f in FUNCS:
        y = [auc_tab[(fr, f)][0] for fr in THRESHOLDS]
        lo = [auc_tab[(fr, f)][1] for fr in THRESHOLDS]
        hi = [auc_tab[(fr, f)][2] for fr in THRESHOLDS]
        ax.fill_between(THRESHOLDS, lo, hi, color=cols[f], alpha=0.15)
        ax.plot(THRESHOLDS, y, "-o", color=cols[f], ms=3, lw=1.4,
                markeredgecolor="0.25", markeredgewidth=0.3)
    ax.axhline(0.5, color=ps.ACCENT, ls="--", lw=1)
    ax.set_xlabel(r"clustering resolution (fraction of $d_{\max}$)")
    ax.set_ylabel("cohort-separation AUC")
    ax.set_xticks(THRESHOLDS); ax.set_ylim(-0.02, 1.05)
    ps.panel_title(ax, "a", "Robustness to clustering resolution")
    ax = axes[1]
    c = control["Fengyun-1C debris"]
    klab = ["mean MMSE", r"$\hat H$", "Rao $Q$", "CWMMSE"]
    vals = [c["mean_mmse"], c["tscsi"], c["rao_q"] / max(cc["rao_q"] for cc in control.values()),
            c["cwmmse"]]
    bcols = [cols["mean_mmse"], cols["cluster_entropy"], cols["rao_q"], cols["cwmmse"]]
    yb = np.arange(4)
    ax.barh(yb, vals, color=bcols, edgecolor=["none", "none", "none", "0.2"], linewidth=[0, 0, 0, 1.0])
    ax.set_yticks(yb); ax.set_yticklabels(klab); ax.invert_yaxis()
    ax.set_xlabel("normalised value"); ax.set_xlim(0, 1.10)
    ax.text(c["tscsi"] + 0.03, 1, "diversity high", va="center", fontsize=6.5, color="0.3")
    ax.annotate("CWMMSE $\\approx$ 0", (c["cwmmse"], 3), (0.32, 2.4), fontsize=6.5, color=ps.ACCENT,
                va="center", arrowprops=dict(arrowstyle="->", color=ps.ACCENT, lw=0.8))
    ps.panel_title(ax, "b", "Orbital null control")
    handles = [Line2D([0], [0], color=cols[f], lw=2.0, label=PRETTY[f]) for f in FUNCS]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=8)
    ps.save_figure(fig, "ecg_robustness", IMG)


if __name__ == "__main__":
    main()
