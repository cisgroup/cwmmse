"""Regenerate every manuscript and ESM figure from the cached analysis outputs.

Requires scripts/analyse_all.py to have been run first (results/*.csv, data/cache/*.npz).
"""
from __future__ import annotations

import importlib


def main():
    for mod in ("figures_main", "figures_esm", "ecg_rigor", "system_figs"):
        print(f"== {mod} ==")
        m = importlib.import_module(mod)
        m.main()
    print("== surrogate_tests (figure only) ==")
    try:
        importlib.import_module("surrogate_tests").figure_only()
    except FileNotFoundError:
        print("  (surrogate CSVs absent; run scripts/surrogate_tests.py to generate them)")
    print("\nNote: the surrogate figure above is redrawn from results/surrogate_*.csv; run "
          "scripts/surrogate_tests.py to recompute the (slow) IAAFT nulls themselves.")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
