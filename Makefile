PYTHON ?= python3
OHIE_RAW_DIR ?= data/ohie/raw/OHIE_Public_Use_Files/OHIE_Data
OHIE_DATA ?= data/ohie/ohie_snap.csv
OHIE_RESULT ?= results/runs/latest/ohie_snap_results.csv
OHIE_EXPECTED ?= results/paper/ohie_snap_results.csv
OHIE_DATA_SHA256 ?= 6612bb4415caef74608d9d0f4e1e84881bb2a6b1d0549299ef18bbf81015fbb8
export PYTHONPATH := src
export MPLCONFIGDIR ?= .matplotlib-cache

.PHONY: install check smoke figures ohie-preprocess ohie verify-ohie reproduce-paper clean

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .

check:
	$(PYTHON) -m unittest discover -s tests

smoke:
	$(PYTHON) scripts/run_simulations.py --profile smoke --study all --seed 20260702 --output-dir results/runs/smoke
	$(PYTHON) scripts/plot_simulations.py --input-dir results/runs/smoke --output-dir figures/reproduced/smoke

figures:
	$(PYTHON) scripts/plot_simulations.py --input-dir results/paper/simulation --output-dir figures/reproduced/paper

ohie-preprocess:
	$(PYTHON) scripts/preprocess_ohie.py --raw-dir $(OHIE_RAW_DIR) --output $(OHIE_DATA)
	@printf '%s  %s\n' '$(OHIE_DATA_SHA256)' '$(OHIE_DATA)' | shasum -a 256 -c -

ohie:
	@printf '%s  %s\n' '$(OHIE_DATA_SHA256)' '$(OHIE_DATA)' | shasum -a 256 -c -
	$(PYTHON) scripts/run_ohie.py --data $(OHIE_DATA) --output $(OHIE_RESULT) --seed 0

verify-ohie: ohie
	diff -u $(OHIE_EXPECTED) $(OHIE_RESULT)

# This executes the manuscript settings: 100 Monte Carlo repetitions at every
# sample size. The largest OLS settings are intentionally expensive.
reproduce-paper:
	@printf '%s  %s\n' '$(OHIE_DATA_SHA256)' '$(OHIE_DATA)' | shasum -a 256 -c -
	$(PYTHON) scripts/run_simulations.py --profile paper --study all --seed 20260702 --output-dir results/runs/paper-independent
	$(PYTHON) scripts/plot_simulations.py --input-dir results/runs/paper-independent --output-dir figures/reproduced/paper-independent
	$(PYTHON) scripts/run_ohie.py --data $(OHIE_DATA) --output results/runs/paper-independent/ohie_snap_results.csv --seed 0
	diff -u $(OHIE_EXPECTED) results/runs/paper-independent/ohie_snap_results.csv

clean:
	rm -rf .matplotlib-cache build dist src/*.egg-info scripts/__pycache__ src/regadj/__pycache__ results/runs figures/reproduced
