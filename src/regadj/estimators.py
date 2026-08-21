"""Regression-adjustment estimators used in the numerical experiments.

All returned variance estimates are on the variance-of-the-estimator scale, so
a 95% interval is ``estimate +/- 1.96 * sqrt(variance)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .models import LinearRegressor, RegressionModel


ModelFactory = Callable[[np.ndarray, np.ndarray, dict[str, object]], RegressionModel]


@dataclass(frozen=True)
class Estimate:
    value: float
    variances: dict[str, float]
    diagnostics: dict[str, float] = field(default_factory=dict)


class _ZeroPredictor:
    """Zero-function convention for an empty regression training subset."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.zeros(x.shape[1], dtype=float)


def _fit_or_zero(
    x: np.ndarray,
    y: np.ndarray,
    model_factory: ModelFactory,
    parameters: dict[str, object],
) -> RegressionModel:
    if y.size == 0:
        return _ZeroPredictor()
    return model_factory(x, y, parameters)


def _validate_inputs(x: np.ndarray, y: np.ndarray, treatment: np.ndarray) -> None:
    if x.ndim != 2:
        raise ValueError("x must have shape (dimension, observations).")
    if y.ndim != 1 or treatment.ndim != 1 or x.shape[1] != y.size or y.size != treatment.size:
        raise ValueError("x, y, and treatment have incompatible shapes.")
    if not np.all(np.isin(treatment, [0, 1])):
        raise ValueError("treatment must be binary.")


def split_data(
    x: np.ndarray,
    y: np.ndarray,
    fit_probability: float,
    mean_probability: float,
    group_probability: float,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct the overlapping fit and averaging subsets from one group."""
    draws = rng.uniform(0.0, 1.0, size=x.shape[1])
    fit_mask = draws < fit_probability / group_probability
    mean_mask = draws > 1.0 - mean_probability / group_probability
    return x[:, fit_mask], y[fit_mask], x[:, mean_mask], y[mean_mask]


def decorrelated_estimator(
    x: np.ndarray,
    y: np.ndarray,
    treatment: np.ndarray,
    treatment_probability: float,
    fit_probability: float,
    model_factory: ModelFactory,
    model_parameters: tuple[dict[str, object], dict[str, object]],
    rng: np.random.RandomState,
) -> Estimate:
    """Compute the decorrelated regression-adjustment estimator.

    The two variance entries are kept separate because both are reported in the
    real-data table. ``root_sum`` is the estimator in Theorem 3; ``young`` is
    the Young/Neyman bound used by the archived simulation figures.
    """
    _validate_inputs(x, y, treatment)
    control_probability = 1.0 - treatment_probability
    if not 0.0 < fit_probability < min(treatment_probability, control_probability):
        raise ValueError("fit_probability must be below both assignment probabilities.")
    numobs = x.shape[1]
    mean_treated = (treatment_probability - fit_probability) / (1.0 - fit_probability)
    mean_control = (control_probability - fit_probability) / (1.0 - fit_probability)

    treated = treatment > 0
    x_fit_t, y_fit_t, x_mean_t, y_mean_t = split_data(
        x[:, treated], y[treated], fit_probability, mean_treated, treatment_probability, rng
    )
    x_fit_c, y_fit_c, x_mean_c, y_mean_c = split_data(
        x[:, ~treated], y[~treated], fit_probability, mean_control, control_probability, rng
    )
    model_t = _fit_or_zero(x_fit_t, y_fit_t, model_factory, model_parameters[1])
    model_c = _fit_or_zero(x_fit_c, y_fit_c, model_factory, model_parameters[0])
    residual_t = y_mean_t - model_t.predict(x_mean_t)
    residual_c = y_mean_c - model_c.predict(x_mean_c)
    prediction_t = model_t.predict(x)
    prediction_c = model_c.predict(x)

    estimate = (
        np.sum(residual_t) / (numobs * mean_treated)
        - np.sum(residual_c) / (numobs * mean_control)
        + np.average(prediction_t - prediction_c)
    )
    ss_t = float(np.sum(residual_t**2))
    ss_c = float(np.sum(residual_c**2))
    root_sum = (
        math.sqrt((1.0 - mean_treated) * ss_t / (numobs * mean_treated**2))
        + math.sqrt((1.0 - mean_control) * ss_c / (numobs * mean_control**2))
    ) ** 2 / numobs
    young = (
        ss_t / (numobs * mean_treated**2) + ss_c / (numobs * mean_control**2)
    ) / numobs
    return Estimate(
        value=float(estimate),
        variances={"root_sum": float(root_sum), "young": float(young)},
        diagnostics={
            "treated_fit_n": float(y_fit_t.size),
            "control_fit_n": float(y_fit_c.size),
            "treated_mean_n": float(y_mean_t.size),
            "control_mean_n": float(y_mean_c.size),
        },
    )


def _group_residual_variances(
    residual_t: np.ndarray,
    residual_c: np.ndarray,
    leverage_t: np.ndarray | None,
    leverage_c: np.ndarray | None,
    numobs: int,
    treatment_probability: float,
) -> dict[str, float]:
    control_probability = 1.0 - treatment_probability
    if leverage_t is None or leverage_c is None:
        paper_t = hc2_t = residual_t**2
        paper_c = hc2_c = residual_c**2
    else:
        # The archived simulation code used squared leave-one-out residuals.
        # We retain that value as ``paper`` and expose the conventional HC2-style
        # alternative to make the historical convention explicit.
        paper_t = (residual_t / (1.0 - leverage_t)) ** 2
        paper_c = (residual_c / (1.0 - leverage_c)) ** 2
        hc2_t = residual_t**2 / (1.0 - leverage_t)
        hc2_c = residual_c**2 / (1.0 - leverage_c)
    scale_t = numobs * treatment_probability**2
    scale_c = numobs * control_probability**2
    return {
        "paper": float((np.sum(paper_t) / scale_t + np.sum(paper_c) / scale_c) / numobs),
        "hc2_style": float((np.sum(hc2_t) / scale_t + np.sum(hc2_c) / scale_c) / numobs),
    }


def direct_regression_adjustment(
    x: np.ndarray,
    y: np.ndarray,
    treatment: np.ndarray,
    treatment_probability: float,
    model_factory: ModelFactory,
    model_parameters: tuple[dict[str, object], dict[str, object]],
) -> Estimate:
    _validate_inputs(x, y, treatment)
    control_probability = 1.0 - treatment_probability
    numobs = x.shape[1]
    treated = treatment > 0
    model_t = _fit_or_zero(
        x[:, treated], y[treated], model_factory, model_parameters[1]
    )
    model_c = _fit_or_zero(
        x[:, ~treated], y[~treated], model_factory, model_parameters[0]
    )
    prediction_t = model_t.predict(x)
    prediction_c = model_c.predict(x)
    estimate = (
        np.inner(y - prediction_t, treatment) / (numobs * treatment_probability)
        - np.inner(y - prediction_c, 1.0 - treatment) / (numobs * control_probability)
        + np.average(prediction_t - prediction_c)
    )
    residual_t = y[treated] - prediction_t[treated]
    residual_c = y[~treated] - prediction_c[~treated]
    leverage_t = np.asarray(model_parameters[1].get("hvec")) if "hvec" in model_parameters[1] else None
    leverage_c = np.asarray(model_parameters[0].get("hvec")) if "hvec" in model_parameters[0] else None
    variances = _group_residual_variances(
        residual_t, residual_c, leverage_t, leverage_c, numobs, treatment_probability
    )
    return Estimate(float(estimate), variances)


def debiased_regression_adjustment(
    x: np.ndarray,
    y: np.ndarray,
    treatment: np.ndarray,
    treatment_probability: float,
    model_parameters: tuple[dict[str, object], dict[str, object]],
) -> Estimate:
    """Lei--Ding debiased OLS adjustment used in the linear simulation."""
    _validate_inputs(x, y, treatment)
    control_probability = 1.0 - treatment_probability
    numobs = x.shape[1]
    treated = treatment > 0
    model_t = LinearRegressor(x[:, treated], y[treated], np.asarray(model_parameters[1]["hvec"]))
    model_c = LinearRegressor(x[:, ~treated], y[~treated], np.asarray(model_parameters[0]["hvec"]))
    prediction_t = model_t.predict(x)
    prediction_c = model_c.predict(x)
    delta = (
        control_probability / treatment_probability * model_t.compute_debias_delta()
        - treatment_probability / control_probability * model_c.compute_debias_delta()
    )
    estimate = (
        np.inner(y - prediction_t, treatment) / (numobs * treatment_probability)
        - np.inner(y - prediction_c, 1.0 - treatment) / (numobs * control_probability)
        + np.average(prediction_t - prediction_c)
        + delta
    )
    residual_t = y[treated] - prediction_t[treated]
    residual_c = y[~treated] - prediction_c[~treated]
    variances = _group_residual_variances(
        residual_t,
        residual_c,
        np.asarray(model_parameters[1]["hvec"]),
        np.asarray(model_parameters[0]["hvec"]),
        numobs,
        treatment_probability,
    )
    return Estimate(float(estimate), variances)


def difference_in_means(
    y: np.ndarray, treatment: np.ndarray, treatment_probability: float
) -> Estimate:
    if y.ndim != 1 or treatment.shape != y.shape:
        raise ValueError("y and treatment must be one-dimensional arrays of equal length.")
    control_probability = 1.0 - treatment_probability
    numobs = y.size
    estimate = (
        np.inner(y, treatment) / (numobs * treatment_probability)
        - np.inner(y, 1.0 - treatment) / (numobs * control_probability)
    )
    variance = (
        np.inner(y**2, treatment) / (numobs * treatment_probability**2)
        + np.inner(y**2, 1.0 - treatment) / (numobs * control_probability**2)
    ) / numobs
    return Estimate(float(estimate), {"plugin": float(variance)})
