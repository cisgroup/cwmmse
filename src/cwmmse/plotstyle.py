"""Shared plotting style for the CWMMSE paper figures.

One import point so every figure is consistent and publication-grade.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "apply", "figsize", "COL_W", "FULL_W",
    "SEQ_CMAP", "seq_norm", "add_colorbar", "seq_fill",
    "viridis_discrete", "okabe_ito", "two_class", "DOMAIN_COLORS", "ACCENT",
    "panel_letters", "panel_title", "panel_titles", "save_figure",
    "LBL_SBAR", "LBL_HHAT", "LBL_SI",
]

LBL_SBAR = r"individual complexity, $\bar S$"
LBL_HHAT = r"ensemble diversity, $\hat H$"
LBL_SI = r"per-record complexity, $S_i$"

COL_W = 3.3
FULL_W = 6.9

SEQ_CMAP_NAME = "viridis"

_OKABE_ITO = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79AC",
    "#56B4E9",
    "#D55E00",
    "#F0E442",
    "#000000",
    "#999999",
]

ACCENT = "#D55E00"

DOMAIN_COLORS = {
    "chaos": "#0072B2",
    "fluids": "#56B4E9",
    "ocean": "#009E73",
    "atmosphere": "#E69F00",
    "ecology": "#CC79AC",
    "maritime": "#999999",
    "astronautics": "#000000",
    "physiology": "#D55E00",
    "geophysics": "#8B4513",
}


def apply():
    """Set the shared rcParams. Call once at the top of every figure script."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "patch.linewidth": 0.6,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.35,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "image.cmap": SEQ_CMAP_NAME,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.07,
        "figure.constrained_layout.w_pad": 0.07,
        "figure.constrained_layout.hspace": 0.06,
        "figure.constrained_layout.wspace": 0.06,
    })
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=_OKABE_ITO[:8])


def figsize(width: str = "col", aspect: float = 0.66):
    """Standard figure size. ``width`` in {'col','full'} or a number of inches."""
    w = {"col": COL_W, "full": FULL_W}.get(width, width)
    return (float(w), float(w) * aspect)


def _cmap():
    import matplotlib as mpl
    return mpl.colormaps[SEQ_CMAP_NAME]


def seq_cmap():
    """The sequential colormap (viridis)."""
    return _cmap()


def __getattr__(name):
    if name == "SEQ_CMAP":
        return _cmap()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def seq_norm(vmin: float, vmax: float):
    import matplotlib as mpl
    return mpl.colors.Normalize(vmin=vmin, vmax=vmax)


def viridis_discrete(n: int):
    """``n`` colours sampled from viridis in [0.08, 0.92] (avoid the dark/yellow extremes).

    For at most ~5 ordered categories that belong to the same family.
    """
    if n <= 0:
        return []
    xs = np.linspace(0.08, 0.92, n) if n > 1 else np.array([0.5])
    cm = _cmap()
    return [cm(float(x)) for x in xs]


def okabe_ito(n: int | None = None):
    """The Okabe-Ito palette (up to 9 entries) for unordered categories."""
    return list(_OKABE_ITO) if n is None else list(_OKABE_ITO[:n])


def two_class():
    """Stable two-class categorical pair (Okabe-Ito blue, orange) for any A-vs-B contrast."""
    return [_OKABE_ITO[0], _OKABE_ITO[1]]


def seq_fill(values, vmin=None, vmax=None, top=0.90):
    """Viridis fill colours for a value array, clamped below pure yellow for contrast on white.

    Normalises ``values`` to [0, 1] then maps through viridis on [0, ``top``] so the largest
    value is a readable olive rather than the near-invisible ``#fde725``.
    """
    vals = np.asarray(values, dtype=float)
    lo = float(np.nanmin(vals)) if vmin is None else float(vmin)
    hi = float(np.nanmax(vals)) if vmax is None else float(vmax)
    if not np.isfinite(hi) or hi <= lo:
        t = np.full(vals.shape, 0.5)
    else:
        t = np.clip((vals - lo) / (hi - lo), 0.0, 1.0)
    cm = _cmap()
    return [cm(float(x) * top) for x in np.nan_to_num(t)]


def add_colorbar(mappable, ax, label: str):
    """Attach a labelled colorbar with fixed geometry (uniform across figures)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    cb = plt.colorbar(mappable, ax=ax, fraction=0.046, pad=0.02, aspect=24)
    cb.set_label(label, fontsize=9)
    cb.locator = MaxNLocator(5)
    cb.update_ticks()
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_linewidth(0.6)
    return cb


def panel_letters(axes, loc=(0.015, 0.985), style="({})", weight="bold", start=0):
    """Annotate each axis with (a), (b), ... at the inside top-left (avoids title collisions)."""
    flat = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(flat):
        letter = chr(ord("a") + start + i)
        ax.text(loc[0], loc[1], style.format(letter), transform=ax.transAxes,
                fontweight=weight, fontsize=10, va="top", ha="left")


def panel_title(ax, letter, text, pad=6):
    """Left-aligned '(a) Title' panel title. Left alignment avoids centre/letter collisions."""
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=10, fontweight="bold", pad=pad)


def panel_titles(axes, titles, start=0, pad=6):
    """Apply panel_title across a list/array of axes with letters a, b, c, ..."""
    flat = np.atleast_1d(axes).ravel()
    for i, (ax, t) in enumerate(zip(flat, titles)):
        panel_title(ax, chr(ord("a") + start + i), t, pad=pad)


def save_figure(fig, stem: str, outdir, formats=("png",), close=True):
    """Write ``stem.png`` (600 dpi) into ``outdir`` (pass ``formats=("png","pdf")`` for vector too).

    Returns the list of written paths.
    """
    import os
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in formats:
        p = os.path.join(outdir, f"{stem}.{ext}")
        fig.savefig(p)
        paths.append(p)
    if close:
        import matplotlib.pyplot as plt
        plt.close(fig)
    for p in paths:
        print("wrote", p)
    return paths
