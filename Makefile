# CWMMSE reproduction pipeline.
#
# Default (`make`) rebuilds every figure OFFLINE from the committed caches. `make repro-full`
# re-fetches and recomputes everything from scratch.
#
# uv users:   make            (runs `uv sync --frozen` then the figures)
# pip users:  set up the venv per README, then   make RUN= figures
#             (RUN= empties the `uv run` prefix so plain `python` in your active venv is used)

RUN ?= uv run
PY  = $(RUN) python

.DEFAULT_GOAL := repro-fast
.PHONY: env test figures figures-quant repro-fast fetch analyse surrogate repro-full verify clean distclean

env:                       ## create/refresh the pinned environment (uv)
	uv sync --frozen

test:                      ## run the offline unit tests
	$(RUN) pytest -q

figures:                   ## rebuild all figures into images/ from committed results + caches
	$(PY) scripts/make_figures.py

figures-quant:             ## rebuild only the quantitative figures (CSV + cache only)
	$(PY) -c "import sys; sys.path.insert(0,'scripts'); import figures_main,figures_esm,ecg_rigor; figures_main.main(); figures_esm.main(); ecg_rigor.main()"

repro-fast: env figures    ## DEFAULT: offline rebuild of every figure

fetch:                     ## download all raw datasets (network)
	@for s in drifters cyclones ais orbits physio seismic starlight gaitndd gnss; do \
		echo "== fetch $$s =="; $(PY) scripts/fetch_$$s.py || echo "  (fetch_$$s skipped/failed; continuing)"; \
	done
	$(PY) scripts/prep_release_data.py

analyse:                   ## recompute all result tables + caches from raw data
	$(PY) scripts/analyse_all.py --fresh

surrogate:                 ## recompute the (slow) IAAFT surrogate nulls
	$(PY) scripts/surrogate_tests.py

repro-full: env fetch analyse figures surrogate  ## full rebuild from scratch

verify: test               ## check master_results.csv against its recorded hash + figures exist
	@$(PY) -c "import hashlib,pathlib,sys; \
p=pathlib.Path('results/master_results.csv'); \
h=hashlib.sha256(p.read_bytes()).hexdigest(); \
ref=pathlib.Path('results/reference/master_results.sha256').read_text().split()[0]; \
print('master_results.csv sha256:', 'OK' if h==ref else 'MISMATCH'); \
sys.exit(0 if h==ref else 1)"
	@for f in validation decomposition complexity_plane ecg_benchmark ecg_robustness esm_all_systems esm_distance surrogate_tests; do \
		test -f images/$$f.png || { echo "MISSING images/$$f.png"; exit 1; }; done
	@for s in chaos turbulence drifters cyclones ais orbits ecg seismic starlight gaitndd gnss; do \
		test -f images/system_$$s.png || { echo "MISSING images/system_$$s.png"; exit 1; }; done
	@echo "verify OK"

clean:                     ## remove generated figures
	rm -f images/*.png

distclean: clean           ## also remove the venv and fetched large data
	rm -rf .venv
	rm -f data/ais/ais_day.zip data/turbulence/data_laminar.npz data/turbulence/data_turbulent.npz
