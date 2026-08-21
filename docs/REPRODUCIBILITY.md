# Reproducibility protocol

## Expected agreement

The simulation data, treatment assignments, and decorrelation subsets are
random. Changing `--seed` changes individual point estimates and Monte Carlo
averages. Exact equality to the archived trials is therefore not expected.

An independent run should complete with finite outputs and reproduce the
article's qualitative conclusions. With sufficiently many repetitions, the
distributions of estimation errors, coverage rates, and interval lengths
should agree with their archived counterparts up to Monte Carlo variation.

The OHIE table is different: it uses a fixed auxiliary split seed, so a local
run from the verified analysis file is expected to reproduce the versioned
aggregate table to numerical precision under the archived environment.

## Profiles

| Profile | Sample sizes | Repetitions | Purpose |
|---|---:|---:|---|
| `smoke` | 100, 200 | 3 | Fast end-to-end execution |
| `paper` | Linear: 100--25,600; non-parametric: 100--409,600 | 100 | Full manuscript settings |

Either profile can be overridden with `--repetitions`,
`--linear-sample-sizes`, or `--nonparametric-sample-sizes`.

## Full simulation reproduction

```bash
python scripts/run_simulations.py \
  --profile paper \
  --study linear \
  --seed 20260702 \
  --output-dir results/runs/paper-linear

python scripts/run_simulations.py \
  --profile paper \
  --study nonparametric \
  --seed 20260702 \
  --output-dir results/runs/paper-nonparametric
```

The largest linear cells repeatedly invert matrices with thousands of rows.
Run regimes separately on a machine with sufficient RAM and retain each
generated `metadata.json` file.

## Figure reproduction

```bash
python scripts/plot_simulations.py \
  --input-dir results/paper/simulation \
  --output-dir figures/reproduced/paper
```

The default `variance_paper` column matches the paper-figure convention. To
inspect the theorem root-sum intervals for the decorrelation method, pass
`--variance-column variance_root_sum`.

## OHIE reproduction

First follow [DATA.md](DATA.md): obtain the descriptive and state-programme
public-use Stata files from NBER under its user agreement and generate the
ignored local file `data/ohie/ohie_snap.csv`. Verify that its dimensions and
SHA-256 match the documented values. Then run:

```bash
make ohie-preprocess  # omit if the verified CSV already exists
make verify-ohie
```

The main SNAP analysis uses the baseline SNAP indicator and seven lottery-draw
indicators. Both adjusted methods use OLS. The decorrelation fit probability is
$\sqrt{8/57528}$ and the auxiliary split seed is 0. The observed treated
fraction is used only as a working share in the split rule. Point estimates use
the actual realized arm or auxiliary-subsample counts (Hájek normalization),
rather than an asserted OHIE Bernoulli probability. The reported 95% intervals
are nominal asymptotic intervals: centered root-sum for the decorrelation
method, HC2 for classical regression adjustment, and Neyman for
difference-in-means.

`make verify-ohie` runs the analysis. The generated table is written to
`results/runs/latest/ohie_snap_results.csv`; the versioned aggregate comparison
file is `results/paper/ohie_snap_results.csv`. `make verify-ohie` checks the
derived-data checksum and compares these two files. This reproducible
illustration does not assert that the OHIE lottery exactly follows the
independent Bernoulli design assumed in the main theorem.

## Simulation output schema

Each simulation row is one method in one Monte Carlo trial. Important columns
are:

- `study`, `parameter`, `sample_size`, `dimension`, and `repetition`;
- `method`, `true_ate`, and `estimate`;
- `variance_paper`, the convention used for the archived figures;
- `variance_root_sum` and `variance_young` for the decorrelation estimator; and
- `variance_alternative`, an explicitly labelled diagnostic for the linear
  adjusted and debiased estimators.

CSV rather than pickle is used for the public archive so loading a result file
does not execute Python objects.
