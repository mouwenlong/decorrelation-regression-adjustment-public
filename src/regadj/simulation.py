"""Simulation data-generating processes and Monte Carlo drivers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .estimators import (
    decorrelated_estimator,
    debiased_regression_adjustment,
    difference_in_means,
    direct_regression_adjustment,
)
from .models import InterpolatingRegressogram, LinearRegressor


LINEAR_GAMMAS = (0.6, 0.667, 0.733, 0.8)
HOLDER_EXPONENTS = (0.2, 0.4, 0.6, 0.8)
PAPER_LINEAR_SAMPLE_SIZES = tuple(100 * 2**index for index in range(9))
PAPER_NONPARAMETRIC_SAMPLE_SIZES = tuple(100 * 2**index for index in range(13))


@dataclass(frozen=True)
class SimulationProfile:
    repetitions: int
    linear_sample_sizes: tuple[int, ...]
    nonparametric_sample_sizes: tuple[int, ...]


PROFILES = {
    "smoke": SimulationProfile(3, (100, 200), (100, 200)),
    "paper": SimulationProfile(
        100, PAPER_LINEAR_SAMPLE_SIZES, PAPER_NONPARAMETRIC_SAMPLE_SIZES
    ),
}


def generate_linear_data(
    numobs: int, dimension: int, rng: np.random.RandomState
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate the heavy-tailed OLS simulation instance from the article."""
    x = rng.standard_t(df=2, size=(dimension, numobs))
    x -= np.atleast_2d(np.average(x, axis=1)).T
    beta = np.repeat(1.0 / math.sqrt(dimension), dimension)
    gram = x @ x.T
    try:
        precision = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        precision = np.linalg.pinv(gram)
    leverage = np.sum(x * (precision @ x), axis=0)
    leverage_regression = LinearRegression(fit_intercept=True).fit(x.T, leverage)
    epsilon = leverage - leverage_regression.predict(x.T)
    norm = float(np.sqrt(np.sum(epsilon**2)))
    if norm == 0.0:
        raise ValueError("Bias-maximizing residual construction produced a zero vector.")
    epsilon = epsilon / norm * math.sqrt(numobs)
    y_treated = 4.0 * (x.T @ beta) + epsilon
    y_control = np.zeros(numobs)
    return x, y_treated, y_control, leverage


def generate_nonparametric_data(
    numobs: int, rng: np.random.RandomState, sigma: float = 1.0 / 3.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate the equally spaced Hölder-smooth simulation instance."""
    x = np.arange(numobs, dtype=float) / numobs
    y_treated = np.abs(2.0 * x - 1.0) + sigma * rng.normal(size=numobs)
    return x.reshape(1, numobs), y_treated, np.zeros(numobs)


def _linear_factory(
    x: np.ndarray, y: np.ndarray, parameters: dict[str, object]
) -> LinearRegressor:
    hvec = parameters.get("hvec")
    return LinearRegressor(x, y, None if hvec is None else np.asarray(hvec))


def _regressogram_factory(
    x: np.ndarray, y: np.ndarray, parameters: dict[str, object]
) -> InterpolatingRegressogram:
    return InterpolatingRegressogram(x, y, float(parameters["holder"]))


def _row(
    *,
    study: str,
    parameter: float,
    numobs: int,
    dimension: int,
    repetition: int,
    method: str,
    true_ate: float,
    estimate: float,
    variance_paper: float,
    variance_root_sum: float | None = None,
    variance_young: float | None = None,
    variance_alternative: float | None = None,
) -> dict[str, float | int | str | None]:
    return {
        "study": study,
        "parameter": parameter,
        "sample_size": numobs,
        "dimension": dimension,
        "repetition": repetition,
        "method": method,
        "true_ate": true_ate,
        "estimate": estimate,
        "variance_paper": variance_paper,
        "variance_root_sum": variance_root_sum,
        "variance_young": variance_young,
        "variance_alternative": variance_alternative,
    }


def run_linear_simulation(
    *,
    sample_sizes: tuple[int, ...],
    gammas: tuple[float, ...] = LINEAR_GAMMAS,
    repetitions: int = 100,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    treatment_probability = 0.5
    rows: list[dict[str, float | int | str | None]] = []
    for gamma in gammas:
        for numobs in sample_sizes:
            dimension = int(math.ceil(numobs**gamma))
            fit_probability = min(math.sqrt(dimension / numobs), 0.25)
            for repetition in range(repetitions):
                x, y1, y0, leverage = generate_linear_data(numobs, dimension, rng)
                treatment = rng.binomial(1, treatment_probability, size=numobs).astype(float)
                observed = y1 * treatment + y0 * (1.0 - treatment)
                true_ate = float(np.average(y1 - y0))
                parameters = (
                    {"hvec": leverage[treatment == 0]},
                    {"hvec": leverage[treatment > 0]},
                )
                dc = decorrelated_estimator(
                    x,
                    observed,
                    treatment,
                    treatment_probability,
                    fit_probability,
                    _linear_factory,
                    parameters,
                    rng,
                )
                adjusted = direct_regression_adjustment(
                    x,
                    observed,
                    treatment,
                    treatment_probability,
                    _linear_factory,
                    parameters,
                )
                debiased = debiased_regression_adjustment(
                    x, observed, treatment, treatment_probability, parameters
                )
                dim = difference_in_means(observed, treatment, treatment_probability)
                rows.extend(
                    [
                        _row(
                            study="linear",
                            parameter=gamma,
                            numobs=numobs,
                            dimension=dimension,
                            repetition=repetition,
                            method="dc",
                            true_ate=true_ate,
                            estimate=dc.value,
                            variance_paper=dc.variances["young"],
                            variance_root_sum=dc.variances["root_sum"],
                            variance_young=dc.variances["young"],
                        ),
                        _row(
                            study="linear",
                            parameter=gamma,
                            numobs=numobs,
                            dimension=dimension,
                            repetition=repetition,
                            method="adj",
                            true_ate=true_ate,
                            estimate=adjusted.value,
                            variance_paper=adjusted.variances["paper"],
                            variance_alternative=adjusted.variances["hc2_style"],
                        ),
                        _row(
                            study="linear",
                            parameter=gamma,
                            numobs=numobs,
                            dimension=dimension,
                            repetition=repetition,
                            method="dim",
                            true_ate=true_ate,
                            estimate=dim.value,
                            variance_paper=dim.variances["plugin"],
                        ),
                        _row(
                            study="linear",
                            parameter=gamma,
                            numobs=numobs,
                            dimension=dimension,
                            repetition=repetition,
                            method="debiased",
                            true_ate=true_ate,
                            estimate=debiased.value,
                            variance_paper=debiased.variances["paper"],
                            variance_alternative=debiased.variances["hc2_style"],
                        ),
                    ]
                )
    return pd.DataFrame(rows)


def run_nonparametric_simulation(
    *,
    sample_sizes: tuple[int, ...],
    holders: tuple[float, ...] = HOLDER_EXPONENTS,
    repetitions: int = 100,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    treatment_probability = 0.5
    rows: list[dict[str, float | int | str | None]] = []
    for holder in holders:
        for numobs in sample_sizes:
            fit_probability = min(numobs ** (-1.0 / (2.0 + 1.0 / holder)), 0.25)
            for repetition in range(repetitions):
                x, y1, y0 = generate_nonparametric_data(numobs, rng)
                treatment = rng.binomial(1, treatment_probability, size=numobs).astype(float)
                observed = y1 * treatment + y0 * (1.0 - treatment)
                true_ate = float(np.average(y1 - y0))
                parameters = ({"holder": holder}, {"holder": holder})
                dc = decorrelated_estimator(
                    x,
                    observed,
                    treatment,
                    treatment_probability,
                    fit_probability,
                    _regressogram_factory,
                    parameters,
                    rng,
                )
                adjusted = direct_regression_adjustment(
                    x,
                    observed,
                    treatment,
                    treatment_probability,
                    _regressogram_factory,
                    parameters,
                )
                dim = difference_in_means(observed, treatment, treatment_probability)
                rows.extend(
                    [
                        _row(
                            study="nonparametric",
                            parameter=holder,
                            numobs=numobs,
                            dimension=1,
                            repetition=repetition,
                            method="dc",
                            true_ate=true_ate,
                            estimate=dc.value,
                            variance_paper=dc.variances["young"],
                            variance_root_sum=dc.variances["root_sum"],
                            variance_young=dc.variances["young"],
                        ),
                        _row(
                            study="nonparametric",
                            parameter=holder,
                            numobs=numobs,
                            dimension=1,
                            repetition=repetition,
                            method="adj",
                            true_ate=true_ate,
                            estimate=adjusted.value,
                            variance_paper=adjusted.variances["paper"],
                        ),
                        _row(
                            study="nonparametric",
                            parameter=holder,
                            numobs=numobs,
                            dimension=1,
                            repetition=repetition,
                            method="dim",
                            true_ate=true_ate,
                            estimate=dim.value,
                            variance_paper=dim.variances["plugin"],
                        ),
                    ]
                )
    return pd.DataFrame(rows)
