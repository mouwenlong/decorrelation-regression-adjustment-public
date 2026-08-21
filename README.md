# Replication code for decorrelated regression adjustment

This repository provides the code and documented workflow for reproducing the
numerical results in
[*A decorrelation method for general regression adjustment in randomized
experiments*](https://arxiv.org/abs/2311.10076) by Fangzhou Su, Wenlong Mou,
Peng Ding, and Martin J. Wainwright.

It contains:

- the linear-regression simulations in the main article;
- the non-parametric interpolation simulations in the supplement;
- the Oregon Health Insurance Experiment (OHIE) SNAP participation
  illustration;
- the trial-level Monte Carlo results and regenerated figure counterparts for
  the paper.

The decorrelation estimator uses auxiliary randomization. Simulation runs with
different seeds are not expected to reproduce individual values exactly; the
target is agreement in the reported distributions and qualitative conclusions.
The OHIE illustration fixes its auxiliary split seed. See
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Quick start

Python 3.11 is recommended for the archived dependency versions.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
make check
make smoke
```

`make smoke` runs every simulation method at small settings and regenerates the
corresponding plots. It uses no OHIE records, writes only to ignored output
directories, and does not overwrite the versioned paper results.

To regenerate figures from the archived 100-repetition simulation results:

```bash
make figures
```

## Paper-to-code map

| Paper result | Experimental settings | Run command | Versioned result |
|---|---|---|---|
| Main Figures: OLS MSE, coverage, and CI length | $d=\lceil n^\gamma\rceil$, $\gamma\in\{0.6,0.667,0.733,0.8\}$, 100 trials | `python scripts/run_simulations.py --profile paper --study linear ...` | `results/paper/simulation/linear_trials.csv.gz` |
| Supplement Figures: interpolating regressogram | $\alpha\in\{0.2,0.4,0.6,0.8\}$, 100 trials | `python scripts/run_simulations.py --profile paper --study nonparametric ...` | `results/paper/simulation/nonparametric_trials.csv.gz` |
| OHIE SNAP table | 57,528 observations, the pre-notification SNAP indicator and seven lottery-draw indicators, split seed 0 | Follow [docs/DATA.md](docs/DATA.md), then run `make ohie` | `results/paper/ohie_snap_results.csv` |

The complete linear paper profile is computationally expensive because its
largest cells repeatedly fit high-dimensional OLS. The archived trial-level
results allow immediate figure regeneration; the smoke profile exercises the
same implementation at tractable sizes. Full commands are in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). `make reproduce-paper`
requires the checksum-verified local OHIE analysis file and checks it before
starting the expensive simulation runs.

## Repository structure

```text
data/ohie/             OHIE acquisition instructions and local-data exclusions
docs/                  Reproduction, data, and results documentation
figures/paper/         Regenerated counterparts of the article and supplement figures
results/paper/         Trial-level simulation results and aggregate OHIE table
scripts/               Experiment, plotting, and preprocessing entry points
src/regadj/            Estimator and simulation implementation
```

## Variance conventions

The code names every variance convention explicitly. The archived simulation
figures use the conservative Young/Neyman bound (`variance_paper` and
`variance_young`). The theorem's root-sum estimator is also stored as
`variance_root_sum`. In the OHIE illustration, all point estimators use the
realized arm or auxiliary-subsample counts (Hájek normalization). Its three
reported intervals are nominal asymptotic intervals: a centered root-sum
interval for the decorrelation method, HC2 for classical regression adjustment,
and the Neyman variance estimate for difference-in-means.

## Data

The OHIE source files and row-level derived data are not redistributed in this
repository. Obtain the public-use release from the
[official NBER page](https://www.nber.org/research/data/oregon-health-insurance-experiment-data),
DOI [10.60592/rx0z-sp89](https://doi.org/10.60592/rx0z-sp89), after reviewing
and accepting its user agreement. Then use the repository's preprocessing
script to generate the ignored local analysis file. Run `make ohie` to reproduce
the aggregate table or `make verify-ohie` to check the local data checksum and
compare the regenerated table with the versioned result. Exact instructions,
expected dimensions, and the expected SHA-256 checksum are in
[docs/DATA.md](docs/DATA.md).

## Citation and license

Citation metadata are in [CITATION.cff](CITATION.cff). The MIT license applies
only to the authors' software and documentation, not to OHIE data obtained from
NBER.
