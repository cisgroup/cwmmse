"""Fetch the UCR StarLightCurves dataset (variable-star light curves) for the astronomy case.

Served open by the UEA/UCR ``timeseriesclassification.com`` mirror; three classes (Cepheid,
Eclipsing Binary, RR Lyrae) are subsampled to a compact ``data/starlight/starlight.npz``.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

URL = "https://www.timeseriesclassification.com/aeon-toolkit/StarLightCurves.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "starlight"
CLASSES = {1: "Cepheid", 2: "Eclipsing binary", 3: "RR Lyrae"}
N_PER = 250


def _download(url: str) -> bytes:
    import subprocess
    try:
        with urlopen(url, timeout=300) as r:  # noqa: S310
            return r.read()
    except Exception:  # noqa: BLE001
        return subprocess.run(["curl", "-sS", "-L", "-m", "300", url],
                              capture_output=True, check=True).stdout


def _parse(txt: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(txt), sep=r"\s+", header=None, dtype="float32")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Downloading StarLightCurves ({URL}) ...")
    blob = _download(URL)
    zf = zipfile.ZipFile(io.BytesIO(blob))
    frames = [_parse(zf.read(n)) for n in ("StarLightCurves_TRAIN.txt", "StarLightCurves_TEST.txt")]
    df = pd.concat(frames, ignore_index=True)
    labels = np.rint(df.iloc[:, 0].to_numpy()).astype(int)
    series = df.iloc[:, 1:].to_numpy(dtype="float32")
    rng = np.random.default_rng(0)
    cache = {}
    for code, name in CLASSES.items():
        idx = np.where(labels == code)[0]
        if idx.size > N_PER:
            idx = rng.choice(idx, N_PER, replace=False)
        cache[name] = series[idx]
        print(f"  {name:<18} n={len(idx)} length={series.shape[1]}")
    np.savez_compressed(OUT / "starlight.npz", **cache)
    print(f"  wrote {OUT / 'starlight.npz'} ({(OUT / 'starlight.npz').stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
