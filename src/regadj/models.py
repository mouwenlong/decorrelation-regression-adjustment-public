"""Outcome-regression models used by the manuscript experiments."""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np
from sklearn.linear_model import LinearRegression


class RegressionModel(Protocol):
    """Minimal interface required by the adjustment estimators."""

    def predict(self, x: np.ndarray) -> np.ndarray: ...


class LinearRegressor:
    """Minimum-Euclidean-norm OLS, matching the manuscript convention."""

    def __init__(self, x: np.ndarray, y: np.ndarray, hvec: np.ndarray | None = None) -> None:
        self.x = x
        self.y = y
        self.hvec = hvec
        self.model = LinearRegression(fit_intercept=True).fit(x.T, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x.T)

    def compute_debias_delta(self) -> float:
        if self.hvec is None:
            raise ValueError("The debiased estimator requires leverage values.")
        residuals = self.y - self.predict(self.x)
        return float(np.dot(self.hvec, residuals) / self.y.shape[0])


class InterpolatingRegressogram:
    """Shrinkage regressogram indexed by its actual training-sample size.

    Empty bins have fitted value zero, and predictions at training covariate
    values are overwritten by their observed outcomes.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, holder: float) -> None:
        x_flat = np.asarray(x).reshape(-1)
        order = np.argsort(x_flat)
        self.x = x_flat[order]
        self.y = y[order]
        self.holder = holder
        self.numobs = self.x.shape[0]
        if self.numobs == 0:
            raise ValueError("The regression fit subset is empty.")
        self.numbins = int(math.ceil(self.numobs ** (1.0 / (1.0 + 2.0 * holder))))
        self.fitfunc = np.zeros(self.numbins)
        bin_index = np.minimum(np.floor(self.numbins * self.x).astype(int), self.numbins - 1)
        for index in range(self.numbins):
            selected = bin_index == index
            self.fitfunc[index] = float(np.average(self.y[selected])) if np.any(selected) else 0.0
        shrinkage = 1.0 - self.numobs ** (-holder / (1.0 + 2.0 * holder))
        self.fitfunc *= shrinkage

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_flat = np.asarray(x).reshape(-1)
        nearest = np.searchsorted(self.x, x_flat, side="left")
        nearest = np.minimum(nearest, self.numobs - 1)
        in_sample = self.x[nearest] == x_flat
        output = self.y[nearest].copy()
        bin_index = np.minimum(np.floor(self.numbins * x_flat).astype(int), self.numbins - 1)
        output[~in_sample] = self.fitfunc[bin_index[~in_sample]]
        return output
