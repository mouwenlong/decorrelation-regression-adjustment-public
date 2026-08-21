from __future__ import annotations

import unittest

import numpy as np

from regadj.estimators import decorrelated_estimator


class _ConstantRng:
    def __init__(self, value: float) -> None:
        self.value = value

    def uniform(self, low: float, high: float, size: int) -> np.ndarray:
        del low, high
        return np.full(size, self.value, dtype=float)


class _MeanModel:
    def __init__(self, y: np.ndarray) -> None:
        self.mean = float(np.mean(y))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[1], self.mean, dtype=float)


def _mean_factory(
    x: np.ndarray, y: np.ndarray, parameters: dict[str, object]
) -> _MeanModel:
    del x, parameters
    return _MeanModel(y)


class EmptySubsetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x = np.array([[0.0, 1.0]])
        self.y = np.array([2.0, -1.0])
        self.treatment = np.array([1.0, 0.0])
        self.parameters = ({}, {})

    def test_empty_fit_subsets_use_zero_predictors(self) -> None:
        def failing_factory(
            x: np.ndarray, y: np.ndarray, parameters: dict[str, object]
        ) -> _MeanModel:
            del x, y, parameters
            raise AssertionError("factory must not be called for an empty fit subset")

        estimate = decorrelated_estimator(
            self.x,
            self.y,
            self.treatment,
            treatment_probability=0.5,
            fit_probability=0.01,
            model_factory=failing_factory,
            model_parameters=self.parameters,
            rng=_ConstantRng(0.5),  # type: ignore[arg-type]
        )

        self.assertTrue(np.isfinite(estimate.value))
        self.assertEqual(estimate.diagnostics["treated_fit_n"], 0.0)
        self.assertEqual(estimate.diagnostics["control_fit_n"], 0.0)
        self.assertEqual(estimate.diagnostics["treated_mean_n"], 1.0)
        self.assertEqual(estimate.diagnostics["control_mean_n"], 1.0)

    def test_empty_mean_subsets_give_finite_zero_variances(self) -> None:
        estimate = decorrelated_estimator(
            self.x,
            self.y,
            self.treatment,
            treatment_probability=0.5,
            fit_probability=0.01,
            model_factory=_mean_factory,
            model_parameters=self.parameters,
            rng=_ConstantRng(0.0),  # type: ignore[arg-type]
        )

        self.assertTrue(np.isfinite(estimate.value))
        self.assertEqual(estimate.diagnostics["treated_mean_n"], 0.0)
        self.assertEqual(estimate.diagnostics["control_mean_n"], 0.0)
        self.assertEqual(estimate.variances["root_sum"], 0.0)
        self.assertEqual(estimate.variances["young"], 0.0)


if __name__ == "__main__":
    unittest.main()
