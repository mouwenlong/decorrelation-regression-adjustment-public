# Versioned results

## OHIE SNAP illustration

The manuscript-table settings are $n=57{,}528$, with 19,829 lottery-selected
observations and 37,699 controls. The eight adjustment variables are the
pre-notification SNAP participation indicator and seven lottery-draw
indicators. The observed treated fraction is 0.3446843276 and is used only as a
working share for the auxiliary split. Point estimators use actual realized
counts (Hájek normalization). Both adjusted methods use OLS; the fit
probability is $\sqrt{8/57528}=0.0117924856$, and the auxiliary split seed is 0.

| Method | Point estimate | Nominal 95% CI length |
|---|---:|---:|
| Decorrelated regression adjustment, centered root-sum | 0.014919 | 0.012071 |
| Classical regression adjustment, HC2 | 0.015370 | 0.011902 |
| Difference-in-means, Neyman | 0.025856 | 0.016526 |

Machine-readable values at higher precision and split diagnostics
are in `results/paper/ohie_snap_results.csv`. The true effect is unknown in this
application, so these rows compare point estimates and interval lengths rather
than empirical coverage. The application is a reproducible illustration; it
does not claim that the OHIE assignment follows the independent Bernoulli
design of the main theorem.

## Simulation archive

The files under `results/paper/simulation/` contain all trial-level rows used
for the paper figures, converted from the authors' historical pickle files into
non-executable compressed CSV:

- `linear_trials.csv.gz`: 14,400 rows;
- `nonparametric_trials.csv.gz`: 15,600 rows.

The figures in `figures/paper/` are generated exclusively from these CSV files.
Running `make figures` produces the same curves in a separate output directory.
`results/paper/SHA256SUMS` records checksums for the versioned aggregate and
simulation result archives. The expected checksum of the locally generated
OHIE analysis file is documented separately in `docs/DATA.md`.

## Interpretation of random reruns

Do not compare a fresh Monte Carlo mean with the corresponding archived mean
using an exact tolerance. Compare the estimation-error distributions, coverage
rates, interval lengths, and qualitative trends at matching settings. The OHIE
table is the exception because its auxiliary seed is fixed.
