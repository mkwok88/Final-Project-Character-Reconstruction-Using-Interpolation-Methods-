"""Check held-out scoring, fair sampling, and explicit numerical failures."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import (
    METHODS, kept_indices, main, reconstruction_error, run_experiment,
    summarize_results,
)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(5, dtype=float)
        self.char = {"label": "a", "sample_id": 42, "x": t, "y": t**2}

    def test_scores_only_removed_points(self):
        # Linear interpolation at both removed points misses y=t^2 by 1.
        error = reconstruction_error(self.char, np.array([0, 2, 4]), "Piecewise linear")
        expected = 1 / np.hypot(4, 16)
        self.assertAlmostEqual(error["rmse"], expected)
        self.assertAlmostEqual(error["max"], expected)

    def test_error_is_invariant_to_size_and_translation(self):
        transformed = dict(self.char, x=17 * self.char["x"] + 8,
                           y=17 * self.char["y"] - 20)
        idx = kept_indices(5, 2)
        for method in METHODS:
            with self.subTest(method=method):
                first = reconstruction_error(self.char, idx, method)
                second = reconstruction_error(transformed, idx, method)
                self.assertAlmostEqual(first["rmse"], second["rmse"])

    def test_actual_retention_includes_endpoints_for_exactly_three_methods(self):
        t = np.arange(10, dtype=float)
        char = {"label": "b", "x": t, "y": t**2}
        summary, samples = run_experiment([char], k_values=[3])
        self.assertEqual(len(summary), 3)
        self.assertEqual(len(samples), 3)
        self.assertEqual({row["method"] for row in samples},
                         {"Piecewise linear", "Lagrange", "Cubic spline"})
        for row in samples:
            self.assertEqual(row["n_kept"], 4)
            self.assertAlmostEqual(row["percent_kept"], 40.0)

    def test_nonfinite_reconstruction_is_counted_as_failure(self):
        def broken(t_nodes, x_nodes, y_nodes, t_eval):
            return np.full_like(t_eval, np.nan), np.full_like(t_eval, np.inf)

        with patch.dict(METHODS, {"Lagrange": broken}):
            summary, samples = run_experiment([self.char], k_values=[2])
        for row in summary:
            if row["method"].startswith("Lagrange"):
                self.assertEqual(row["failed_characters"], 1)
                self.assertEqual(row["valid_characters"], 0)
                self.assertEqual(row["median_rmse"], float("inf"))
                self.assertEqual(row["mean_rmse"], float("inf"))
                self.assertEqual(row["p90_rmse"], float("inf"))
        self.assertTrue(all(row["sample_id"] == 42 for row in samples))

    def test_all_methods_use_the_same_retained_points(self):
        t = np.arange(10, dtype=float)
        char = {"label": "c", "x": t, "y": t**2}
        observed = []

        def record_nodes(t_nodes, x_nodes, y_nodes, t_eval):
            observed.append(t_nodes.copy())
            return t_eval.copy(), t_eval**2

        with patch.dict(METHODS, {method: record_nodes for method in METHODS}):
            run_experiment([char], k_values=[3])
        self.assertEqual(len(observed), 3)
        for nodes in observed:
            np.testing.assert_array_equal(nodes, [0, 3, 6, 9])

    def test_p90_includes_failures_in_ranking(self):
        sample_rows = [
            {"method": "example", "k": 2, "rmse": value, "max_error": value,
             "percent_kept": 50.0, "status": "ok" if np.isfinite(value) else "nonfinite"}
            for value in [0.01] * 8 + [float("inf")] * 2
        ]
        row = summarize_results(sample_rows)[0]
        self.assertEqual(row["p90_rmse"], float("inf"))
        self.assertEqual(row["failed_characters"], 2)
        self.assertAlmostEqual(row["median_rmse"], 0.01)

    def test_large_finite_errors_have_finite_medians(self):
        sample_rows = [
            {"method": "example", "k": 2, "rmse": 1e308, "max_error": 1e308,
             "percent_kept": 50.0, "status": "ok"} for _ in range(2)
        ]
        row = summarize_results(sample_rows)[0]
        self.assertEqual(row["median_rmse"], 1e308)
        self.assertEqual(row["median_max_error"], 1e308)
        self.assertEqual(row["mean_rmse"], 1e308)

    def test_invalid_evaluations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "held-out"):
            reconstruction_error(self.char, np.arange(5), "Cubic spline")
        with self.assertRaisesRegex(ValueError, "positive"):
            reconstruction_error(dict(self.char, x=np.zeros(5), y=np.zeros(5)),
                                 np.array([0, 4]), "Cubic spline")
        with self.assertRaises(ValueError):
            run_experiment([], [3])

    def test_invalid_cli_configuration_fails_before_running(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["--k-values", "1"], ["--max-per-letter", "0"],
                         ["--k-values", "3", "--primary-k", "10"]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as error:
                    main(argv)
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
