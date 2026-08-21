#!/usr/bin/env python3
"""Preprocess the OHIE public-use files for the SNAP illustration."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


REQUIRED_FILES = [
    "oregonhie_descriptive_vars.dta",
    "oregonhie_stateprograms_vars.dta",
]

OUTCOME = "snap_ever_matchn_30sep2009"
COVARIATE = "snap_ever_prenotify07"
DRAW_COLUMN = "draw_lottery"
DRAW_COVARIATES = [f"draw_{draw}" for draw in range(2, 9)]
EXPECTED_ROWS = 57_528
EXPECTED_COVARIATES = 8


def preprocess_dataset(raw_dir: Path, out_file: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (raw_dir / name).exists()]
    if missing:
        formatted = "\n".join(f"  - {name}" for name in missing)
        raise FileNotFoundError(
            f"Missing OHIE raw files in {raw_dir}:\n{formatted}\n"
            "Place the OHIE public-use .dta files in this directory or pass --raw-dir."
        )

    read_options = {"convert_categoricals": False}
    descriptive_stats = pd.read_stata(
        raw_dir / "oregonhie_descriptive_vars.dta", **read_options
    )
    state_programs = pd.read_stata(
        raw_dir / "oregonhie_stateprograms_vars.dta", **read_options
    )
    descriptive_stats = descriptive_stats[
        ["person_id", "treatment", "numhh_list", DRAW_COLUMN]
    ]
    required_state_columns = ["person_id", OUTCOME, COVARIATE]
    missing_state_columns = [
        column for column in required_state_columns if column not in state_programs
    ]
    if missing_state_columns:
        raise ValueError(
            "Missing required columns in oregonhie_stateprograms_vars.dta: "
            f"{missing_state_columns}."
        )
    state_programs = state_programs[required_state_columns]

    ohie_df = pd.merge(
        descriptive_stats,
        state_programs,
        on="person_id",
        how="inner",
        validate="one_to_one",
    )

    # Code 1 means that the lottery-list entrant signed up only themself.  This
    # restriction is fixed using the pre-lottery descriptive file.
    ohie_df = ohie_df.loc[ohie_df["numhh_list"] == 1].copy()
    ohie_df.sort_values("person_id", kind="mergesort", inplace=True)
    draw_dummies = pd.get_dummies(
        ohie_df[DRAW_COLUMN], prefix="draw", dtype=int
    )
    expected_draw_columns = ["draw_1"] + DRAW_COVARIATES
    if list(draw_dummies.columns) != expected_draw_columns:
        raise ValueError(
            "Unexpected lottery-draw levels after the cohort restriction: "
            f"found {list(draw_dummies.columns)}, expected {expected_draw_columns}."
        )
    ohie_df.rename(columns={"treatment": "D", OUTCOME: "Y"}, inplace=True)
    ohie_df = pd.concat(
        [
            ohie_df[["D", "Y", COVARIATE]].reset_index(drop=True),
            draw_dummies[DRAW_COVARIATES].reset_index(drop=True),
        ],
        axis=1,
    )

    # The selected SNAP variables are complete in the public-use release.  Fail
    # rather than silently changing the analysis cohort if a different release
    # has missing values.
    if ohie_df.isna().any().any():
        missing_counts = ohie_df.isna().sum()
        missing_counts = missing_counts[missing_counts > 0].to_dict()
        raise ValueError(
            f"Unexpected missing values in SNAP analysis columns: {missing_counts}"
        )
    for column in ["D", "Y", COVARIATE] + DRAW_COVARIATES:
        if set(ohie_df[column].unique()) != {0, 1}:
            raise ValueError(f"Expected binary column {column!r} with values 0 and 1.")

    expected_shape = (EXPECTED_ROWS, EXPECTED_COVARIATES + 2)
    if ohie_df.shape != expected_shape:
        raise ValueError(
            f"Preprocessed OHIE data have shape {ohie_df.shape[0]} x {ohie_df.shape[1]}; "
            f"expected {expected_shape[0]} rows, {EXPECTED_COVARIATES} covariates, "
            f"and {expected_shape[1]} columns in total."
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    ohie_df.to_csv(out_file, index=False)
    print(
        f"Wrote {out_file} for outcome {OUTCOME!r} and covariate {COVARIATE!r} "
        f"with shape {ohie_df.shape[0]} x {ohie_df.shape[1]}"
    )
    print(f"SHA-256: {hashlib.sha256(out_file.read_bytes()).hexdigest()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "data" / "ohie" / "raw" / "OHIE_Public_Use_Files" / "OHIE_Data",
        help="Directory containing the OHIE public-use .dta files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "ohie" / "ohie_snap.csv",
        help="Path to write the preprocessed CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preprocess_dataset(args.raw_dir, args.output)


if __name__ == "__main__":
    main()
