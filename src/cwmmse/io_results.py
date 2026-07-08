"""Helpers to persist figure/analysis outputs so figures are reproducible."""
from __future__ import annotations

import csv
import os

import numpy as np

__all__ = ["append_row", "append_rows", "save_arrays", "load_arrays", "RESULTS_DIR"]

RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "results"))


def _read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _write_rows(path, rows, fieldnames):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def append_row(path, row: dict, key: str = "label"):
    """Idempotent upsert of ``row`` into the CSV at ``path``, keyed by column ``key``.

    Rows with a matching ``key`` value are replaced; the column set is the union of
    existing columns and the new row's keys, in first-seen order.
    """
    rows = _read_rows(path)
    fieldnames = list(rows[0].keys()) if rows else []
    for k in row:
        if k not in fieldnames:
            fieldnames.append(k)
    row = {k: ("" if v is None else v) for k, v in row.items()}
    replaced = False
    for i, existing in enumerate(rows):
        if str(existing.get(key, "")) == str(row.get(key, "")):
            rows[i] = row
            replaced = True
            break
    if not replaced:
        rows.append(row)
    _write_rows(path, rows, fieldnames)
    return path


def append_rows(path, rows, key: str = "label"):
    for r in rows:
        append_row(path, r, key=key)
    return path


def save_arrays(path, **arrays):
    """Save named numpy arrays to ``path`` (.npz)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})
    print("wrote", path)
    return path


def load_arrays(path):
    return np.load(path, allow_pickle=True)
