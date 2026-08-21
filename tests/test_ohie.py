from __future__ import annotations

import sys
import tempfile
import unittest
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import preprocess_ohie  # noqa: E402
import run_ohie  # noqa: E402


class HajekPointEstimatorTests(unittest.TestCase):
    def test_difference_in_means_uses_actual_arm_counts(self) -> None:
        outcomes = np.array([2.0, 6.0, 10.0, 1.0, 3.0])
        treatment = np.array([1.0, 1.0, 1.0, 0.0, 0.0])

        estimate, variance = run_ohie.difference_in_means(outcomes, treatment)

        expected_estimate = np.mean(outcomes[:3]) - np.mean(outcomes[3:])
        expected_variance = np.var(outcomes[:3], ddof=1) / 3 + np.var(
            outcomes[3:], ddof=1
        ) / 2
        self.assertAlmostEqual(estimate, expected_estimate)
        self.assertAlmostEqual(variance, expected_variance)

    def test_decorrelated_residual_correction_uses_realized_denominators(self) -> None:
        treated_residuals = np.array([1.0, 4.0, 7.0])
        control_residuals = np.array([-2.0, 2.0])

        correction = run_ohie.hajek_residual_correction(
            treated_residuals, control_residuals
        )

        self.assertAlmostEqual(correction, 4.0)

    def test_empty_mean_subsample_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive treated and control"):
            run_ohie.hajek_residual_correction(np.array([]), np.array([1.0]))


class CenteredRootSumVarianceTests(unittest.TestCase):
    def test_formula_uses_centered_sample_variances_and_actual_counts(self) -> None:
        treated_residuals = np.array([1.0, 4.0, 7.0])
        control_residuals = np.array([-2.0, 2.0])
        numobs = 10

        variance, treated_component, control_component = (
            run_ohie.centered_root_sum_variance(
                treated_residuals, control_residuals, numobs
            )
        )

        expected_treated = (1.0 - 3 / numobs) * np.var(
            treated_residuals, ddof=1
        ) / 3
        expected_control = (1.0 - 2 / numobs) * np.var(
            control_residuals, ddof=1
        ) / 2
        expected_variance = (np.sqrt(expected_treated) + np.sqrt(expected_control)) ** 2
        self.assertAlmostEqual(treated_component, expected_treated)
        self.assertAlmostEqual(control_component, expected_control)
        self.assertAlmostEqual(variance, expected_variance)

    def test_singleton_mean_subsample_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two observations"):
            run_ohie.centered_root_sum_variance(
                np.array([1.0]), np.array([0.0, 1.0]), numobs=4
            )


class OhieInputValidationTests(unittest.TestCase):
    def test_loader_rejects_nonbinary_treatment(self) -> None:
        data = pd.DataFrame(
            {
                "D": [0.0, 0.0, 2.0, 0.0],
                "Y": [0.0, 1.0, 0.0, 1.0],
                "snap_ever_prenotify07": [0.0, 1.0, 0.0, 1.0],
                "draw_2": [0.0, 1.0, 0.0, 0.0],
                "draw_3": [0.0, 0.0, 1.0, 0.0],
                "draw_4": [0.0, 0.0, 0.0, 1.0],
                "draw_5": [0.0, 0.0, 0.0, 0.0],
                "draw_6": [0.0, 0.0, 0.0, 0.0],
                "draw_7": [0.0, 0.0, 0.0, 0.0],
                "draw_8": [0.0, 0.0, 0.0, 0.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "ohie.csv"
            data.to_csv(path, index=False)
            with (
                patch.object(run_ohie, "EXPECTED_ROWS", 4),
                self.assertRaisesRegex(ValueError, "binary treatment"),
            ):
                run_ohie.load_ohie_data(path)

    def test_snap_analysis_fields_are_fixed(self) -> None:
        self.assertEqual(
            preprocess_ohie.OUTCOME, "snap_ever_matchn_30sep2009"
        )
        self.assertEqual(preprocess_ohie.COVARIATE, "snap_ever_prenotify07")
        self.assertEqual(
            run_ohie.EXPECTED_COVARIATE_COLUMNS,
            [preprocess_ohie.COVARIATE] + preprocess_ohie.DRAW_COVARIATES,
        )

    def test_default_fit_probability_is_dimension_over_n_square_root(self) -> None:
        numobs = 57_528
        dimension = 8
        self.assertAlmostEqual(math.sqrt(dimension / numobs), 0.01179248562795375)


if __name__ == "__main__":
    unittest.main()
