# CWMMSE — Clustering-Weighted Multivariate Multiscale Sample Entropy

Reproducible code for the paper **"Quantifying the complexity of trajectory ensembles with
clustering-weighted multivariate multiscale sample entropy."**

CWMMSE measures the complexity of an *ensemble* of trajectories produced by one system, rather than
of a single time series. It combines **within-trajectory complexity** (multivariate multiscale
sample entropy) with **between-trajectory diversity** (clustering), so an ensemble scores high only
when its members are both individually complex and collectively varied:

$$\mathrm{CWMMSE} = \sum_{i} \left(-p_i \ln p_i\right) S_i$$

where trajectories are grouped into clusters $C_i$ with relative frequency $p_i = |C_i| / N$, and
$S_i$ is the mean per-trajectory sample entropy of cluster $i$. The method is demonstrated on eleven
systems spanning chaos, turbulence, oceanography, meteorology, physiology, geophysics, astronomy,
astronautics and geodesy.

## Repository layout

```
.
├── src/cwmmse/     # the installable package (entropy, clustering, weighting, per-system loaders)
├── scripts/        # pipeline: fetch_*.py -> analyse_all.py -> make_figures.py (+ studies)
├── tests/          # pytest unit tests (offline, self-contained)
├── data/           # small frozen inputs + analysis caches (large raw data is fetched)
├── results/        # frozen result tables (master_results.csv is canonical)
├── images/         # publication figures (600 dpi PNG)
├── Makefile        # one-command reproduction (see below)
└── reproduce.py    # same, for systems without `make`
```

## Installation

With [uv](https://docs.astral.sh/uv/) (recommended; uses the pinned `uv.lock`):

```bash
uv sync
uv run pytest        # offline unit tests
```

With pip:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Python ≥ 3.11 is required. Geographic figures use `cartopy` (already a dependency); if its coastline
data is unavailable the map panels fall back to plain longitude/latitude axes.

## Reproducing the paper

The default target rebuilds **every figure offline** from the small frozen caches — no downloads:

```bash
make            # == make repro-fast
```

| Target | What it does | Network |
|---|---|---|
| `make repro-fast` *(default)* | rebuild all figures into `images/` from `results/*.csv` + `data/cache/*.npz` + committed inputs | no |
| `make test` | run the unit tests | no |
| `make figures-quant` | rebuild only the quantitative figures (CSV + cache only) | no |
| `make fetch` | download all raw datasets (and the full turbulence pair, if configured) | yes |
| `make analyse` | recompute all result tables + caches from raw data (`analyse_all.py --fresh`) | no¹ |
| `make surrogate` | recompute the (slow) IAAFT surrogate nulls | no¹ |
| `make repro-full` | `fetch` → `analyse` → figures → `surrogate`, from scratch | yes |
| `make verify` | run tests and check `results/master_results.csv` against its recorded hash | no |

¹ offline because the frozen ECG/turbulence caches are committed; a `repro-full` run re-fetches first.
Without `make`: `python reproduce.py --fast` / `--full` / `--test`.

Every stochastic step is seeded, so given identical inputs the numbers reproduce. A few sources drift
over time (satellite two-line elements, the GNSS station list); their frozen inputs are committed and
the fetchers are for optional refresh only.

The supplementary robustness studies are reproduced by `scripts/{sensitivity,threshold_robustness,weighting_study}.py`.
`master_results.csv` is the canonical results table; `results/reference/master_results.sha256` pins its hash.

## Data and licenses

Every dataset is open and needs no credentials; small frozen inputs are committed so results reproduce
offline, and `scripts/fetch_*.py` re-download the raw data on demand. **Third-party datasets keep their
own licenses — please honour and cite them.** The code is MIT-licensed; the derived caches and figures
bundled here are CC-BY-4.0.

| System | Source | License |
|---|---|---|
| Deterministic chaos | *simulated* (Lorenz, Rössler) | — |
| Fluid turbulence | cmrsim particle simulation (included in `data/turbulence/`) | CC-BY-4.0 |
| Ocean drifters | NOAA Global Drifter Program (ERDDAP) | public domain |
| Tropical cyclones | NOAA IBTrACS v04r01 | public domain |
| Maritime vessels | Marine Cadastre US AIS | public domain |
| Satellite orbits / debris | CelesTrak two-line elements + SGP4 | free, with attribution |
| ECG cohorts | PhysioNet PTB-XL 1.0.3 | CC-BY-4.0 |
| Seismic record | IRIS/EarthScope FDSN (station IU.ANMO) | open |
| Variable stars | UCR StarLightCurves | free for research |
| Neurodegenerative gait | PhysioNet gaitndd | ODC-By |
| Crustal motion (GNSS) | Nevada Geodetic Laboratory (IGS20) | open |

The full laminar/turbulent particle-velocity ensembles are included in `data/turbulence/`; a small
`turbulence_sample.npz` also ships as a fallback. They were generated with `cmrsim` by advecting
particles through a U-bend CFD velocity field (laminar: deterministic advection; turbulent: stochastic
Reynolds-stress fluctuations). AIS ships only the ~2 MB filtered subset the analysis uses, not the full
daily archive.

## The eleven systems

| System | Role | Contrast |
|---|---|---|
| Deterministic chaos (Lorenz, Rössler) | validation | CWMMSE peaks in the chaotic regime |
| Fluid turbulence | complexity-driven | turbulent ≫ laminar |
| Ocean drifters | diversity-driven reversal | calm Sargasso > energetic Gulf Stream |
| Tropical cyclones | cross-domain | East Pacific > North Atlantic > West Pacific |
| Maritime vessels (AIS) | cross-domain | fishing/passenger > lane-following cargo |
| Satellite orbits / debris | negative control | ≈ 0 despite high diversity |
| ECG cohorts (PTB-XL) | flagship | healthy > infarction, though per-record complexity is tied |
| Seismic record (Tohoku) | cross-domain | pre-event noise > coherent wave train |
| Variable stars (StarLightCurves) | diversity-driven reversal | eclipsing binaries > pulsators |
| Neurodegenerative gait | cross-domain | disease > control |
| Crustal motion (GNSS) | complexity-driven | plate boundary ≫ interior |

## Citation

Please cite both the paper and the archived software release (see `CITATION.cff`):

> Tian, C. and Hackl, J. *Quantifying the complexity of trajectory ensembles with clustering-weighted
> multivariate multiscale sample entropy.* (2026). <!-- paper DOI: TBD -->

Software archive DOI: *to be minted on acceptance* (Zenodo).

## License

Code is released under the MIT License (`LICENSE`). Bundled derived data and figures are CC-BY-4.0;
third-party datasets retain their own licenses (see the table above).

## Acknowledgements

This work has been supported by a grant from the Fund for Energy Research with Corporate Partners
administered by the Andlinger Center for Energy and the Environment at Princeton University.
