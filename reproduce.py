"""Cross-platform reproduction driver, a thin wrapper for users without ``make``.

``--fast`` rebuilds all figures offline from the committed caches; ``--full`` re-fetches,
re-analyses and rebuilds from scratch; ``--test`` runs the unit tests.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
FETCHERS = ("drifters", "cyclones", "ais", "orbits", "physio",
            "seismic", "starlight", "gaitndd", "gnss")


def run(*args: str) -> None:
    print("+", " ".join(args))
    subprocess.run(args, cwd=ROOT, check=True)


def fast() -> None:
    run(sys.executable, str(SCRIPTS / "make_figures.py"))


def full() -> None:
    for name in FETCHERS:
        try:
            run(sys.executable, str(SCRIPTS / f"fetch_{name}.py"))
        except subprocess.CalledProcessError:
            print(f"  (fetch_{name} skipped/failed; continuing)")
    run(sys.executable, str(SCRIPTS / "prep_release_data.py"))
    run(sys.executable, str(SCRIPTS / "analyse_all.py"), "--fresh")
    run(sys.executable, str(SCRIPTS / "make_figures.py"))
    run(sys.executable, str(SCRIPTS / "surrogate_tests.py"))


def test() -> None:
    run(sys.executable, "-m", "pytest", "-q")


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce CWMMSE figures and results.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--fast", action="store_true", help="offline figure rebuild from committed caches")
    group.add_argument("--full", action="store_true", help="re-fetch, re-analyse and rebuild from scratch")
    group.add_argument("--test", action="store_true", help="run the unit tests")
    args = ap.parse_args()
    if args.test:
        test()
    elif args.fast:
        fast()
    elif args.full:
        full()


if __name__ == "__main__":
    main()
