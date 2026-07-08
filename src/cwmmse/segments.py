"""Central segment-ensemble construction for every system in the paper.

Each ``load_<system>()`` returns an ordered dict mapping a group label to an
``(n, window, d)`` array of equal-length trajectory segments.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
TURB_DIR = DATA / "turbulence"

SYSTEM_SPECS = {
    "chaos":      dict(m=(2, 2, 2), tau=(1, 1, 1), r=0.2,  threshold=("abs", 10000.0), domain="chaos",        name="Deterministic chaos"),
    "turbulence": dict(m=(1, 1, 1), tau=(1, 1, 1), r=0.15, threshold=("frac", 0.3),    domain="fluids",       name="Fluid turbulence", grouped=100),
    "drifters":   dict(m=(2, 2),    tau=(1, 1),    r=0.15, threshold=("frac", 0.3),    domain="ocean",        name="Ocean drifters"),
    "cyclones":   dict(m=(2, 2),    tau=(1, 1),    r=0.15, threshold=("frac", 0.3),    domain="atmosphere",   name="Tropical cyclones"),
    "ais":        dict(m=(2, 2),    tau=(1, 1),    r=0.15, threshold=("frac", 0.3),    domain="maritime",     name="Maritime vessels"),
    "orbits":     dict(m=(2, 2, 2), tau=(1, 1, 1), r=0.2,  threshold=("frac", 0.3),    domain="astronautics", name="Satellite orbits"),
    "ecg":        dict(m=(2, 2, 2), tau=(1, 1, 1), r=0.15, threshold=("frac", 0.3),    domain="physiology",   name="ECG cohorts"),
    "seismic":    dict(m=(2, 2, 2), tau=(1, 1, 1), r=0.15, threshold=("frac", 0.3),    domain="geophysics",   name="Seismic record"),
    "starlight":  dict(m=(2,),      tau=(1,),      r=0.2,  threshold=("frac", 0.3),    domain="astronomy",    name="Variable stars"),
    "gaitndd":    dict(m=(2, 2),    tau=(1, 1),    r=0.15, threshold=("frac", 0.3),    domain="gait",         name="Gait (neurodegenerative)"),
    "gnss":       dict(m=(2, 2, 2), tau=(1, 1, 1), r=0.15, threshold=("frac", 0.3),    domain="geodesy",      name="Crustal motion (GNSS)"),
}


def _to_array(segs):
    """Stack a list of equal-length (window, d) segments to (n, window, d)."""
    arr = np.asarray(segs, dtype=float)
    return arr


def load_chaos():
    from cwmmse.systems import simulate_ensemble
    cases = [
        ("Lorenz", {"rho": 0.1}, "fixed point"),
        ("Lorenz", {"rho": 14}, "transition"),
        ("Lorenz", {"rho": 28}, "chaotic"),
        ("Lorenz", {"rho": 100}, "periodic"),
        ("Rossler", {"a": 0.1, "b": 0.1, "c": 5.7}, "periodic"),
        ("Rossler", {"a": 0.2, "b": 0.2, "c": 6.0}, "quasi-periodic"),
        ("Rossler", {"a": 0.2, "b": 0.2, "c": 5.7}, "chaotic"),
    ]
    out = OrderedDict()
    for system, params, regime in cases:
        traj = simulate_ensemble(system, params, n_traj=100, seed=0)
        out[f"{system} {regime}"] = np.asarray(traj, dtype=float)
    return out


def load_turbulence():
    """Laminar/turbulent particle-velocity ensembles.

    Prefers the full ``data_{laminar,turbulent}.npz`` pair; falls back to the
    committed ``turbulence_sample.npz`` for offline reproduction.
    """
    out = OrderedDict()
    full = {name: TURB_DIR / f"data_{name}.npz" for name in ("laminar", "turbulent")}
    if all(p.exists() for p in full.values()):
        for name, path in full.items():
            out[name] = np.load(path)["trajectory"].astype(float)
        return out
    sample = TURB_DIR / "turbulence_sample.npz"
    if sample.exists():
        z = np.load(sample)
        for name in ("laminar", "turbulent"):
            if name in z.files:
                out[name] = z[name].astype(float)
    return out


def load_drifters():
    from cwmmse.drifters import load_drifter_csv, windowed_segments
    out = OrderedDict()
    for name in ("gulf_stream", "sargasso"):
        path = DATA / "drifters" / f"{name}.csv"
        if not path.exists():
            continue
        df = load_drifter_csv(path)
        segs = windowed_segments(df, window=120)
        if len(segs) >= 3:
            out[name] = _to_array(segs)
    return out


def load_cyclones():
    from cwmmse.cyclones import load_ibtracs
    from cwmmse.trajectories import ensemble_velocity_segments
    out = OrderedDict()
    for basin in ("NA", "EP", "WP"):
        path = DATA / "cyclones" / f"ibtracs.{basin}.csv"
        if not path.exists():
            continue
        df = load_ibtracs(path)
        segs = ensemble_velocity_segments(
            df, "sid", "time_s", "lat", "lon",
            window=24, dt_nominal=10_800.0, dt_tol=0.5, min_speed=1.0,
        )
        if len(segs) >= 3:
            out[basin] = _to_array(segs)
    return out


def load_ais():
    from cwmmse.ais import load_ais_csv
    from cwmmse.trajectories import ensemble_resampled_segments
    path = DATA / "ais" / "ais_subset.csv.gz"
    out = OrderedDict()
    if not path.exists():
        return out
    df = load_ais_csv(path)
    groups = {
        "cargo/tanker": ["cargo", "tanker"],
        "fishing/towing": ["fishing", "towing"],
        "passenger": ["passenger"],
    }
    for label, cats in groups.items():
        sub = df[df["category"].isin(cats)]
        segs = ensemble_resampled_segments(
            sub, "id", "time_s", "lat", "lon",
            window=20, dt=60.0, max_gap=300.0, min_speed=0.5,
        )
        if len(segs) >= 3:
            out[label] = _to_array(segs)
    return out


def load_orbits():
    from cwmmse.orbits import orbit_segments, parse_tle
    out = OrderedDict()
    groups = {
        "starlink": "Starlink",
        "fengyun-1c-debris": "Fengyun-1C debris",
        "cosmos-2251-debris": "Cosmos-2251 debris",
    }
    for stem, label in groups.items():
        path = DATA / "orbits" / f"{stem}.tle"
        if not path.exists():
            continue
        tles = parse_tle(path)
        segs = orbit_segments(tles, n_steps=90, step_seconds=60.0, max_objects=200)
        if len(segs) >= 3:
            out[label] = _to_array(segs)
    return out


def load_seismic():
    from cwmmse.seismic import load_waveform_npz, window_segments
    path = DATA / "seismic" / "tohoku_anmo.npz"
    out = OrderedDict()
    if not path.exists():
        return out
    wf = load_waveform_npz(path)
    sr = wf["sampling_rate"]
    segs, times = window_segments(wf["data"], int(60.0 * sr), sr, wf["origin_offset_s"])
    during_start, during_end = 12 * 60, 72 * 60
    phases = {
        "before (noise)": [s for s, t in zip(segs, times) if t < during_start],
        "during (waves)": [s for s, t in zip(segs, times) if during_start <= t < during_end],
        "after (coda)": [s for s, t in zip(segs, times) if t >= during_end],
    }
    for label, group in phases.items():
        if len(group) >= 3:
            out[label] = _to_array(group)
    return out


def load_starlight():
    """Variable-star light curves (UCR StarLightCurves): {class -> (n, 1024, 1)}."""
    out = OrderedDict()
    path = DATA / "starlight" / "starlight.npz"
    if not path.exists():
        return out
    z = np.load(path)
    for name in ("Cepheid", "Eclipsing binary", "RR Lyrae"):
        if name in z.files:
            out[name] = z[name].astype(float)[:, :, None]
    return out


def load_gaitndd():
    """Neurodegenerative-gait force windows (PhysioNet gaitndd): {group -> (n, 1500, 2)}."""
    out = OrderedDict()
    path = DATA / "gaitndd" / "gaitndd_segments.npz"
    if not path.exists():
        return out
    z = np.load(path)
    for name in ("control", "ALS", "Huntington", "Parkinson"):
        if name in z.files:
            out[name] = z[name].astype(float)
    return out


def load_gnss():
    """GNSS daily E/N/U position windows (Nevada Geodetic Lab): {region -> (n, 500, 3)}."""
    out = OrderedDict()
    path = DATA / "gnss" / "gnss_segments.npz"
    if not path.exists():
        return out
    z = np.load(path)
    for name in ("plate interior", "plate boundary"):
        if name in z.files:
            out[name] = z[name].astype(float)
    return out


ECG_SEG_CACHE = DATA / "physionet" / "ecg_segments.npz"


def load_ecg(n_per: int = 120, allow_stream: bool = True):
    """Return {'NORM': (n,1000,3), 'MI': (n,1000,3)} from a local cache, streaming if needed."""
    out = OrderedDict()
    if ECG_SEG_CACHE.exists():
        z = np.load(ECG_SEG_CACHE)
        for cohort in ("NORM", "MI"):
            if f"{cohort}_segments" in z:
                out[cohort] = z[f"{cohort}_segments"].astype(float)
        if out:
            return out
    if not allow_stream:
        return out
    from cwmmse.physionet import diagnostic_label, load_index, stream_record
    idx_path = DATA / "physionet" / "ptbxl_database.csv"
    if not idx_path.exists():
        return out
    idx = load_index(idx_path)
    idx["label"] = idx["scp_codes"].map(diagnostic_label)
    leads, length = (0, 1, 7), 1000
    cache = {}
    for cohort in ("NORM", "MI"):
        files = idx[idx["label"] == cohort]["filename_lr"].head(n_per).tolist()
        segs = []
        for fname in files:
            try:
                sig = stream_record(fname, leads)
            except Exception:  # noqa: BLE001
                continue
            if sig.shape[0] >= length and np.isfinite(sig).all():
                segs.append(sig[:length])
        if len(segs) >= 3:
            out[cohort] = _to_array(segs)
            cache[f"{cohort}_segments"] = out[cohort]
    if cache:
        ECG_SEG_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ECG_SEG_CACHE, **cache)
    return out


LOADERS = {
    "chaos": load_chaos,
    "turbulence": load_turbulence,
    "drifters": load_drifters,
    "cyclones": load_cyclones,
    "ais": load_ais,
    "orbits": load_orbits,
    "ecg": load_ecg,
    "seismic": load_seismic,
    "starlight": load_starlight,
    "gaitndd": load_gaitndd,
    "gnss": load_gnss,
}


def load_system(system: str):
    """Load the group->array dict for one system name."""
    return LOADERS[system]()
