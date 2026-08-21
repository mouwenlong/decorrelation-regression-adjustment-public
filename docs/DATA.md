# OHIE data provenance and local preparation

## Source and terms

The real-data illustration uses the Oregon Health Insurance Experiment public-use
release distributed by the National Bureau of Economic Research:

> Oregon Health Insurance Experiment Public Use Data. NBER.
> <https://doi.org/10.60592/rx0z-sp89>

Use the [official NBER data page](https://www.nber.org/research/data/oregon-health-insurance-experiment-data)
to review the current user agreement and obtain the files. At the time this
package was prepared, the download required an NBER login. Do not automate or
bypass that provider-mediated step.

The agreement prohibits attempts to identify subjects, contact known subjects,
commercial use, and unlawful use, and it requires publications to cite the
data. It does not expressly grant a license to redistribute source files or
row-level derived data. For that reason, neither is included in this
repository. Consult the current official NBER page for the controlling terms.

## Expected local analysis file

The preprocessing script creates the Git-ignored file
`data/ohie/ohie_snap.csv`. For the public-use release used in the article, it
has:

- 57,528 rows;
- 19,829 lottery-selected observations and 37,699 controls;
- treatment column `D`;
- outcome column `Y`, corresponding to `snap_ever_matchn_30sep2009`, the
  indicator of any personal SNAP participation between the matched lottery
  notification date and 30 September 2009;
- the pre-notification SNAP participation indicator
  `snap_ever_prenotify07` and seven indicators for lottery draws 2--8;
- 10 columns in total; and
- no individual identifier.

Expected SHA-256:

```text
6612bb4415caef74608d9d0f4e1e84881bb2a6b1d0549299ef18bbf81015fbb8
```

Publishing the checksum permits exact verification without redistributing the
row-level file.

## Preprocessing

After accepting the NBER terms and downloading the public-use archive, place
these two Stata files in
`data/ohie/raw/OHIE_Public_Use_Files/OHIE_Data/`:

- `oregonhie_descriptive_vars.dta`;
- `oregonhie_stateprograms_vars.dta`.

Then run:

```bash
make ohie-preprocess
shasum -a 256 data/ohie/ohie_snap.csv
```

The script:

1. merges the descriptive and state-programme files by `person_id`;
2. retains lottery-list entries for which the individual listed only themself
   (source code `numhh_list == 1`, labelled `signed self up`);
3. uses lottery selection as treatment and
   `snap_ever_matchn_30sep2009` as the post-notification SNAP outcome;
4. uses `snap_ever_prenotify07` as the baseline outcome and encodes
   `draw_lottery` as the seven indicators `draw_2`, ..., `draw_8`, following
   the lottery-draw adjustment used in the official QJE replication code;
5. verifies that the selected analysis fields are complete and binary;
6. sorts by `person_id`, drops the identifier, household-listing field, and
   reference draw; and
7. writes the canonical column order `D`, `Y`, the baseline SNAP indicator,
   then the seven draw indicators.

If your raw files are elsewhere, pass their directory explicitly:

```bash
python scripts/preprocess_ohie.py \
  --raw-dir /path/to/OHIE_Public_Use_Files/OHIE_Data \
  --output data/ohie/ohie_snap.csv
```

Finally, reproduce and compare the aggregate manuscript table:

```bash
make verify-ohie
```

The analysis script centres and scales the eight retained covariates after
loading the CSV. It does not standardize the treatment or outcome. All three
point estimators use actual arm or auxiliary-subsample counts (Hájek
normalization). The observed treated fraction,
$19829/57528=0.3446843276\ldots$, is used only as a working share when
constructing the auxiliary split; it is not asserted to be the OHIE design
probability. The versioned expected output is
`results/paper/ohie_snap_results.csv`.
