#!/usr/bin/env python3
"""Run the OHIE SNAP real-data illustration."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parents[1]

METHOD_LABELS = {
    "dc_root_sum": "Decorrelated regression adjustment (Hájek)",
    "adj": "Classical regression adjustment (Hájek)",
    "dim": "Difference-in-means (Hájek)",
}

VARIANCE_LABELS = {
    "dc_root_sum": "Centered root-sum (nominal)",
    "adj": "Huber-White HC2 (nominal)",
    "dim": "Neyman (nominal)",
}

EXPECTED_ROWS = 57_528
EXPECTED_COVARIATES = 8
EXPECTED_COVARIATE_COLUMNS = ["snap_ever_prenotify07"] + [
    f"draw_{draw}" for draw in range(2, 9)
]


class OutcomeRegressor:
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.model = LinearRegression(fit_intercept=True).fit(x.T, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x.T)


def split_data(
    x: np.ndarray,
    y: np.ndarray,
    fit_probability: float,
    mean_probability: float,
    group_probability: float,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    numobs = x.shape[1]
    draws = rng.uniform(0.0, 1.0, size=numobs)
    fit_mask = draws < fit_probability / group_probability
    mean_mask = draws > 1.0 - mean_probability / group_probability
    return x[:, fit_mask], y[fit_mask], x[:, mean_mask], y[mean_mask]


def hajek_residual_correction(
    treated_residuals: np.ndarray, control_residuals: np.ndarray
) -> float:
    """Return the actual-count (Hájek) residual mean contrast."""
    if treated_residuals.size == 0 or control_residuals.size == 0:
        raise ValueError(
            "Hájek normalization requires positive treated and control mean-subsample counts."
        )
    return float(np.mean(treated_residuals) - np.mean(control_residuals))


def centered_root_sum_variance(
    treated_residuals: np.ndarray,
    control_residuals: np.ndarray,
    numobs: int,
) -> tuple[float, float, float]:
    """Return the nominal centered root-sum variance and its arm components."""
    treated_count = treated_residuals.size
    control_count = control_residuals.size
    if treated_count < 2 or control_count < 2:
        raise ValueError(
            "The centered root-sum variance requires at least two observations "
            "in each mean subsample."
        )
    if treated_count > numobs or control_count > numobs:
        raise ValueError("Mean-subsample counts cannot exceed the full sample size.")

    treated_variance = (
        (1.0 - treated_count / numobs)
        * float(np.var(treated_residuals, ddof=1))
        / treated_count
    )
    control_variance = (
        (1.0 - control_count / numobs)
        * float(np.var(control_residuals, ddof=1))
        / control_count
    )
    combined = (math.sqrt(treated_variance) + math.sqrt(control_variance)) ** 2
    return float(combined), float(treated_variance), float(control_variance)


def decorrelated_estimator(
    x: np.ndarray,
    y: np.ndarray,
    treatment: np.ndarray,
    working_treated_share: float,
    fit_probability: float,
    rng: np.random.RandomState,
) -> tuple[float, float, dict[str, float]]:
    working_control_share = 1.0 - working_treated_share
    numobs = x.shape[1]
    if not 0.0 < fit_probability < min(working_treated_share, working_control_share):
        raise ValueError(
            "fit_probability must lie strictly between zero and both observed arm shares."
        )
    mean_probability = (working_treated_share - fit_probability) / (
        1.0 - fit_probability
    )
    control_mean_probability = (working_control_share - fit_probability) / (
        1.0 - fit_probability
    )

    x_treated = x[:, treatment > 0]
    y_treated = y[treatment > 0]
    x_control = x[:, treatment == 0]
    y_control = y[treatment == 0]

    x_fit_treated, y_fit_treated, x_mean_treated, y_mean_treated = split_data(
        x_treated,
        y_treated,
        fit_probability,
        mean_probability,
        working_treated_share,
        rng,
    )
    x_fit_control, y_fit_control, x_mean_control, y_mean_control = split_data(
        x_control,
        y_control,
        fit_probability,
        control_mean_probability,
        working_control_share,
        rng,
    )

    if y_fit_treated.size == 0 or y_fit_control.size == 0:
        raise ValueError(
            "The decorrelation split produced an empty fit subsample; choose a larger "
            "fit probability or a different seed."
        )
    if y_fit_treated.size < 2 or y_fit_control.size < 2:
        raise ValueError(
            "OLS requires at least two observations in each fit subsample."
        )
    if y_mean_treated.size == 0 or y_mean_control.size == 0:
        raise ValueError(
            "The decorrelation split produced an empty mean subsample; choose a "
            "different fit probability or seed."
        )

    model_treated = OutcomeRegressor(x_fit_treated, y_fit_treated)
    model_control = OutcomeRegressor(x_fit_control, y_fit_control)
    treated_predictions = model_treated.predict(x_mean_treated)
    control_predictions = model_control.predict(x_mean_control)
    treated_residuals = y_mean_treated - treated_predictions
    control_residuals = y_mean_control - control_predictions

    full_treated_predictions = model_treated.predict(x)
    full_control_predictions = model_control.predict(x)
    estimate = (
        hajek_residual_correction(treated_residuals, control_residuals)
        + np.average(full_treated_predictions - full_control_predictions)
    )

    variance_root_sum, treated_variance, control_variance = centered_root_sum_variance(
        treated_residuals, control_residuals, numobs
    )

    diagnostics = {
        "treated_fit_n": float(x_fit_treated.shape[1]),
        "control_fit_n": float(x_fit_control.shape[1]),
        "treated_mean_n": float(x_mean_treated.shape[1]),
        "control_mean_n": float(x_mean_control.shape[1]),
        "max_abs_prediction": max(
            float(np.max(np.abs(full_treated_predictions))),
            float(np.max(np.abs(full_control_predictions))),
        ),
        "treated_residual_variance": float(np.var(treated_residuals, ddof=1)),
        "control_residual_variance": float(np.var(control_residuals, ddof=1)),
        "treated_variance_component": treated_variance,
        "control_variance_component": control_variance,
    }
    return float(estimate), float(variance_root_sum), diagnostics


def fully_interacted_hc2_variance(
    x: np.ndarray, y: np.ndarray, treatment: np.ndarray
) -> tuple[float, float]:
    numobs = y.shape[0]
    x_centered = x.T - np.mean(x.T, axis=0, keepdims=True)
    design = np.column_stack(
        [np.ones(numobs), treatment, x_centered, x_centered * treatment[:, None]]
    )
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ coef

    gram_inv = np.linalg.pinv(design.T @ design)
    leverages = np.einsum("ij,jk,ik->i", design, gram_inv, design)
    weights = residuals**2 / np.maximum(1.0 - leverages, np.finfo(float).eps)
    robust_covariance = gram_inv @ (design.T * weights) @ design @ gram_inv
    return float(coef[1]), float(robust_covariance[1, 1])


def direct_regression_adjustment(
    x: np.ndarray,
    y: np.ndarray,
    treatment: np.ndarray,
) -> tuple[float, float]:
    treated = treatment == 1
    control = treatment == 0

    model_treated = OutcomeRegressor(x[:, treated], y[treated])
    model_control = OutcomeRegressor(x[:, control], y[control])
    yhat_treated = model_treated.predict(x)
    yhat_control = model_control.predict(x)

    estimate = (
        hajek_residual_correction(
            y[treated] - yhat_treated[treated],
            y[control] - yhat_control[control],
        )
        + np.average(yhat_treated - yhat_control)
    )
    _, variance = fully_interacted_hc2_variance(x, y, treatment)
    return float(estimate), float(variance)


def difference_in_means(
    y: np.ndarray,
    treatment: np.ndarray,
) -> tuple[float, float]:
    treated_outcomes = y[treatment == 1]
    control_outcomes = y[treatment == 0]
    if treated_outcomes.size < 2 or control_outcomes.size < 2:
        raise ValueError(
            "Difference-in-means variance requires at least two observations in each arm."
        )
    estimate = np.mean(treated_outcomes) - np.mean(control_outcomes)
    variance = np.var(treated_outcomes, ddof=1) / treated_outcomes.size + np.var(
        control_outcomes, ddof=1
    ) / control_outcomes.size
    return float(estimate), float(variance)


def load_ohie_data(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"OHIE analysis file not found: {path}. "
            "Follow docs/DATA.md to obtain the NBER public-use files and "
            "generate this Git-ignored file locally."
        )
    data = pd.read_csv(path)
    required = {"D", "Y"}
    if not required.issubset(data.columns):
        raise ValueError(f"{path} must contain columns {sorted(required)}.")

    covariate_columns = [column for column in data.columns if column not in required]
    expected_shape = (EXPECTED_ROWS, EXPECTED_COVARIATES + 2)
    expected_columns = ["D", "Y"] + EXPECTED_COVARIATE_COLUMNS
    if (
        data.shape != expected_shape
        or covariate_columns != EXPECTED_COVARIATE_COLUMNS
        or list(data.columns) != expected_columns
    ):
        raise ValueError(
            f"{path} has shape {data.shape[0]} x {data.shape[1]}; the manuscript "
            f"analysis expects {EXPECTED_ROWS} rows, {EXPECTED_COVARIATES} "
            f"covariates, and columns {expected_columns}. "
            "Check the preprocessing steps and checksum in docs/DATA.md."
        )
    try:
        x = data[covariate_columns].to_numpy(dtype=float).T
        treatment = data["D"].to_numpy(dtype=float)
        y = data["Y"].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path} must contain only numeric analysis columns.") from error
    if not (
        np.all(np.isfinite(x))
        and np.all(np.isfinite(treatment))
        and np.all(np.isfinite(y))
    ):
        raise ValueError(f"{path} contains missing or non-finite analysis values.")
    if set(np.unique(treatment)) != {0.0, 1.0}:
        raise ValueError(f"{path} must contain both binary treatment values 0 and 1.")
    if not set(np.unique(y)).issubset({0.0, 1.0}):
        raise ValueError(f"{path} outcome Y must be binary (0 or 1).")
    if set(np.unique(x)) != {0.0, 1.0}:
        raise ValueError(
            f"{path} SNAP and lottery-draw covariates must contain only binary "
            "values 0 and 1, with both values represented."
        )

    means = np.mean(x, axis=1, keepdims=True)
    stds = np.std(x, axis=1, keepdims=True)
    if np.any(stds == 0):
        constant_columns = [
            covariate_columns[index]
            for index, value in enumerate(stds[:, 0])
            if value == 0
        ]
        raise ValueError(f"Cannot standardize constant covariates: {constant_columns}")
    return (x - means) / stds, treatment, y, covariate_columns


def confidence_row(
    key: str,
    estimate: float,
    variance: float,
    z_value: float,
    regression_spec: str,
    numobs: int,
    dimension: int,
    fit_probability: float | None,
    seed: int | None,
    observed_treated_fraction: float,
    treated_n: int,
    control_n: int,
    extra: dict[str, float] | None = None,
) -> dict[str, float | int | str | None]:
    half_length = z_value * math.sqrt(variance)
    row: dict[str, float | int | str | None] = {
        "method": METHOD_LABELS[key],
        "regression_spec": regression_spec,
        "feature_spec": "linear" if dimension else "none",
        "variance_estimator": VARIANCE_LABELS[key],
        "point_estimate": estimate,
        "variance_estimate": variance,
        "ci_length": 2.0 * half_length,
        "ci_lower": estimate - half_length,
        "ci_upper": estimate + half_length,
        "sample_size": numobs,
        "covariates": dimension,
        "fit_probability": fit_probability,
        "seed": seed,
        "observed_treated_fraction": observed_treated_fraction,
        "treated_n": treated_n,
        "control_n": control_n,
    }
    if extra:
        row.update(extra)
    return row


def run_experiment(args: argparse.Namespace) -> pd.DataFrame:
    x, treatment, y, covariate_columns = load_ohie_data(args.data)
    numobs = y.shape[0]
    dimension = len(covariate_columns)
    treated_n = int(np.sum(treatment == 1))
    control_n = int(np.sum(treatment == 0))
    observed_treated_fraction = treated_n / numobs
    fit_probability = args.fit_probability
    if fit_probability is None:
        fit_probability = math.sqrt(dimension / numobs)
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one.")

    rng = np.random.RandomState(args.seed)
    z_value = NormalDist().inv_cdf(1.0 - args.alpha / 2.0)
    dc_estimate, dc_variance, dc_diagnostics = decorrelated_estimator(
        x,
        y,
        treatment,
        observed_treated_fraction,
        fit_probability,
        rng,
    )
    adj_estimate, adj_variance = direct_regression_adjustment(x, y, treatment)
    dim_estimate, dim_variance = difference_in_means(y, treatment)

    rows = [
        confidence_row(
            "dc_root_sum",
            dc_estimate,
            dc_variance,
            z_value,
            "ols_linear",
            numobs,
            dimension,
            fit_probability,
            args.seed,
            observed_treated_fraction,
            treated_n,
            control_n,
            dc_diagnostics,
        )
    ]
    rows.append(
        confidence_row(
            "adj",
            adj_estimate,
            adj_variance,
            z_value,
            "ols_linear",
            numobs,
            dimension,
            None,
            None,
            observed_treated_fraction,
            treated_n,
            control_n,
        )
    )
    rows.append(
        confidence_row(
            "dim",
            dim_estimate,
            dim_variance,
            z_value,
            "none",
            numobs,
            0,
            None,
            None,
            observed_treated_fraction,
            treated_n,
            control_n,
        )
    )

    result = pd.DataFrame(rows)
    print(f"Data: {args.data}")
    print(f"Sample size: {numobs}")
    print(f"Covariates: {dimension}")
    print(
        "Observed treated fraction (split calibration only): "
        f"{observed_treated_fraction:.10f}"
    )
    print(f"Actual arm counts: treated={treated_n}, control={control_n}")
    print(f"Fit-subsample probability: {fit_probability:.10f}")
    print(f"Seed for decorrelation split: {args.seed}\n")
    print(
        result[
            ["method", "regression_spec", "variance_estimator", "point_estimate", "ci_length"]
        ].to_string(index=False, float_format=lambda value: f"{value:.10g}")
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data" / "ohie" / "ohie_snap.csv"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "runs" / "latest" / "ohie_snap_results.csv",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--fit-probability", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_experiment(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
