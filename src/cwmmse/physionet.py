"""PhysioNet PTB-XL 12-lead ECG index parsing and on-demand record streaming via wfdb."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PTBXL_VERSION = "1.0.3"
PN_BASE = f"ptb-xl/{PTBXL_VERSION}"


def load_index(csv_path: str | Path) -> pd.DataFrame:
    """Load the PTB-XL index (ecg_id, scp_codes, filename_lr)."""
    return pd.read_csv(csv_path, usecols=["ecg_id", "scp_codes", "filename_lr"])


def diagnostic_label(scp_codes: str) -> str:
    """Coarse label from the PTB-XL scp_codes string: NORM, MI, or other.

    Notes
    -----
    MI subtype codes (IMI, AMI, ASMI, ALMI, LMI, ...) all contain the substring 'MI'.
    """
    if "NORM" in scp_codes:
        return "NORM"
    if "MI" in scp_codes:
        return "MI"
    return "other"


def stream_record(filename_lr: str, leads=(0, 1, 7)) -> np.ndarray:
    """Stream one PTB-XL record from PhysioNet and return its (N, len(leads)) signal.

    ``filename_lr`` looks like ``records100/00000/00001_lr``. Default leads are I, II, V2.
    """
    import wfdb

    subdir, record = filename_lr.rsplit("/", 1)
    signal, _fields = wfdb.rdsamp(record, pn_dir=f"{PN_BASE}/{subdir}", channels=list(leads))
    return np.asarray(signal, dtype=float)
