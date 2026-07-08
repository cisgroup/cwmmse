"""Fetch a 3-component broadband waveform around a major earthquake (open IRIS/FDSN data).

Station IU.ANMO, 2011-03-11 Tohoku M9.0; saved to data/seismic/tohoku_anmo.npz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

NET, STA, LOC, CHA = "IU", "ANMO", "00", "BH?"
ORIGIN = UTCDateTime("2011-03-11T05:46:24")
START = ORIGIN - 6 * 60
END = ORIGIN + 3 * 3600
OUT = Path(__file__).resolve().parents[1] / "data" / "seismic"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    st = Client("IRIS").get_waveforms(NET, STA, LOC, CHA, START, END)
    st.merge(fill_value=0)
    st.sort()
    if len(st) < 3:
        raise RuntimeError(f"expected 3 components, got {len(st)}: {st}")
    st.trim(START, END, pad=True, fill_value=0)
    n = min(len(tr.data) for tr in st)
    data = np.column_stack([tr.data[:n].astype(float) for tr in st[:3]])
    dest = OUT / "tohoku_anmo.npz"
    np.savez(dest, data=data, sampling_rate=st[0].stats.sampling_rate,
             origin_offset_s=float(ORIGIN - START))
    print(f"wrote {dest}: {data.shape} @ {st[0].stats.sampling_rate} Hz")


if __name__ == "__main__":
    main()
