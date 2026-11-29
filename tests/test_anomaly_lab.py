"""Tests for anomaly-lab (unittest, stdlib only).

Run:  python -m unittest discover -s tests -v
"""

import csv
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from anomaly_lab.decompose import decompose
from anomaly_lab.detectors import iqr_detector, rolling_zscore, zscore_detector
from anomaly_lab.generator import generate_series, inject_anomalies
from anomaly_lab.isolation import IsolationForest, c_factor
from anomaly_lab.metrics import confusion, precision_recall_f1
from anomaly_lab.plot import plot_comparison, plot_series


class TestZScore(unittest.TestCase):
    def test_flags_known_spike(self):
        # Flat series with one spike 10 units above the rest: its
        # z-score is ~10 sigma, far above the threshold of 3.
        y = np.zeros(100)
        y[50] = 10.0
        mask, scores = zscore_detector(y, threshold=3.0)
        self.assertTrue(mask[50])
        self.assertGreater(scores[50], 9.0)
        self.assertEqual(int(mask.sum()), 1)

    def test_flat_series_flags_nothing(self):
        mask, scores = zscore_detector(np.full(50, 7.0))
        self.assertFalse(mask.any())
        self.assertTrue(np.all(scores == 0.0))

    def test_threshold_respected(self):
        rng = np.random.default_rng(0)
        y = rng.normal(0, 1, size=1000)
        mask3, _ = zscore_detector(y, threshold=3.0)
        mask2, _ = zscore_detector(y, threshold=2.0)
        self.assertGreaterEqual(int(mask2.sum()), int(mask3.sum()))


class TestIQR(unittest.TestCase):
    def test_known_quartiles_and_fence(self):
        # 1..10: numpy (linear interpolation) gives Q1=3.25, Q3=7.75,
        # IQR=4.5, fence=[-3.5, 14.5].
        y = np.arange(1, 11, dtype=float)
        mask, (lower, upper) = iqr_detector(y, k=1.5)
        self.assertAlmostEqual(lower, -3.5)
        self.assertAlmostEqual(upper, 14.5)
        self.assertFalse(mask.any())

    def test_flags_points_outside_fence(self):
        y = np.concatenate([np.arange(1, 11, dtype=float), [20.0, -10.0]])
        mask, _ = iqr_detector(y, k=1.5)
        self.assertTrue(mask[-2])  # 20 > upper fence
        self.assertTrue(mask[-1])  # -10 < lower fence
        self.assertEqual(int(mask.sum()), 2)

    def test_k_changes_fence(self):
        y = np.concatenate([np.arange(1, 11, dtype=float), [12.0]])
        mask_narrow, _ = iqr_detector(y, k=1.5)
        mask_wide, _ = iqr_detector(y, k=3.0)
        self.assertGreaterEqual(int(mask_narrow.sum()),
                                int(mask_wide.sum()))


class TestRollingZScore(unittest.TestCase):
    def test_flags_spike_against_local_baseline(self):
        # A spike in the middle of an otherwise flat series: the
        # trailing window is flat, so the local z-score is huge.
        y = np.zeros(100)
        y[60] = 5.0
        mask, scores = rolling_zscore(y, window=10, threshold=3.0)
        self.assertTrue(mask[60])

    def test_adapts_to_level_shift(self):
        # After a level shift the trailing window re-baselines, so only
        # the first shifted point (at most a few) should flag.
        y = np.concatenate([np.zeros(50), np.full(50, 10.0)])
        mask, _ = rolling_zscore(y, window=20, threshold=3.0,
                                 min_periods=10)
        self.assertLessEqual(int(mask.sum()), 3)

    def test_early_points_not_flagged(self):
        y = np.zeros(20)
        mask, scores = rolling_zscore(y, window=10, threshold=3.0)
        self.assertFalse(mask.any())
        self.assertTrue(np.all(scores[:5] == 0.0))


class TestDecompose(unittest.TestCase):
    def test_linear_trend_recovered(self):
        # A pure line: a symmetric moving average of a line IS the line
        # (interior; edges use truncated windows, so check the interior).
        t = np.arange(240, dtype=float)
        y = 0.5 * t + 2.0
        parts = decompose(y, seasonal_period=24)
        np.testing.assert_allclose(parts["trend"][30:-30], y[30:-30],
                                   atol=1e-9)
        # No seasonality in a pure line.
        self.assertLess(np.abs(parts["seasonal"]).max(), 1e-9)

    def test_pure_sine_seasonal_recovered(self):
        # A pure sine of period 24 averages to ~0 over one full period,
        # so trend ~= 0 and the seasonal component should be the sine.
        t = np.arange(480, dtype=float)
        y = np.sin(2.0 * np.pi * t / 24.0)
        parts = decompose(y, seasonal_period=24)
        # Trend is only reliable in the interior: the moving average
        # uses truncated windows at the edges (see decompose docs).
        self.assertLess(np.abs(parts["trend"][24:-24]).max(), 0.05)
        corr = np.corrcoef(parts["seasonal"], y)[0, 1]
        self.assertGreater(corr, 0.95)

    def test_additive_identity(self):
        t, y = generate_series(200, trend=0.02, seasonal_period=24,
                                seasonal_amp=2.0, noise_std=0.3, seed=7)
        parts = decompose(y, seasonal_period=24)
        recon = parts["trend"] + parts["seasonal"] + parts["residual"]
        np.testing.assert_allclose(recon, y, atol=1e-9)

    def test_seasonal_pattern_sums_to_zero(self):
        _, y = generate_series(300, seed=3)
        parts = decompose(y, seasonal_period=24)
        pattern = parts["seasonal"][:24]
        self.assertAlmostEqual(float(pattern.sum()), 0.0, places=9)


class TestIsolationForest(unittest.TestCase):
    def test_outlier_scores_higher_than_inliers(self):
        rng = np.random.default_rng(0)
        inliers = rng.normal(0, 1, size=200)
        X = np.concatenate([inliers, [15.0]]).reshape(-1, 1)
        forest = IsolationForest(n_trees=100, seed=0).fit(X)
        scores = forest.anomaly_score(X)
        self.assertGreater(scores[-1], 0.6)
        self.assertLess(float(np.median(scores[:-1])), 0.6)
        self.assertGreater(scores[-1] - float(np.median(scores[:-1])), 0.1)

    def test_c_factor_known_values(self):
        self.assertEqual(c_factor(1), 0.0)
        self.assertEqual(c_factor(2), 1.0)
        # c(256) = 2*H(255) - 2*255/256 ~= 10.24 (paper's reference value)
        self.assertAlmostEqual(c_factor(256), 10.244, places=2)

    def test_scores_in_range_and_deterministic(self):
        rng = np.random.default_rng(1)
        X = rng.normal(0, 1, size=(100, 2))
        f1 = IsolationForest(n_trees=50, seed=123).fit(X)
        f2 = IsolationForest(n_trees=50, seed=123).fit(X)
        s1, s2 = f1.anomaly_score(X), f2.anomaly_score(X)
        np.testing.assert_array_equal(s1, s2)
        self.assertTrue(np.all((s1 > 0) & (s1 <= 1)))

    def test_predict_flags_outlier(self):
        rng = np.random.default_rng(2)
        X = np.concatenate([rng.normal(0, 1, 100), [20.0]]).reshape(-1, 1)
        forest = IsolationForest(n_trees=100, seed=5).fit(X)
        self.assertTrue(forest.predict(X)[-1])

    def test_not_fitted_raises(self):
        with self.assertRaises(RuntimeError):
            IsolationForest().anomaly_score(np.array([[1.0]]))


class TestMetrics(unittest.TestCase):
    def test_perfect_detection(self):
        res = precision_recall_f1({3, 7}, {3, 7}, n=20)
        self.assertEqual(res["precision"], 1.0)
        self.assertEqual(res["recall"], 1.0)
        self.assertEqual(res["f1"], 1.0)
        self.assertEqual((res["tp"], res["fp"], res["fn"], res["tn"]),
                         (2, 0, 0, 18))

    def test_empty_prediction(self):
        res = precision_recall_f1({3, 7}, set(), n=20)
        self.assertEqual(res["precision"], 0.0)
        self.assertEqual(res["recall"], 0.0)
        self.assertEqual(res["f1"], 0.0)
        self.assertEqual((res["tp"], res["fp"], res["fn"]), (0, 0, 2))

    def test_partial_detection(self):
        # TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
        res = precision_recall_f1({3, 7}, {3, 9}, n=20)
        self.assertAlmostEqual(res["precision"], 0.5)
        self.assertAlmostEqual(res["recall"], 0.5)
        self.assertAlmostEqual(res["f1"], 0.5)

    def test_boolean_masks_accepted(self):
        true = np.zeros(10, dtype=bool)
        true[2] = True
        pred = np.zeros(10, dtype=bool)
        pred[2] = True
        res = precision_recall_f1(true, pred, n=10)
        self.assertEqual(res["f1"], 1.0)

    def test_confusion_counts(self):
        c = confusion({1, 2, 3}, {2, 3, 4}, n=10)
        self.assertEqual(c, {"tp": 2, "fp": 1, "fn": 1, "tn": 6})


class TestGenerator(unittest.TestCase):
    def test_deterministic_with_same_seed(self):
        t1, y1 = generate_series(200, seed=42)
        t2, y2 = generate_series(200, seed=42)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(t1, t2)

    def test_different_seeds_differ(self):
        _, y1 = generate_series(200, seed=1)
        _, y2 = generate_series(200, seed=2)
        self.assertFalse(np.array_equal(y1, y2))

    def test_no_noise_is_pure_model(self):
        t, y = generate_series(48, trend=0.1, seasonal_period=24,
                                seasonal_amp=2.0, noise_std=0.0, seed=0)
        expected = 0.1 * t + 2.0 * np.sin(2 * np.pi * t / 24)
        np.testing.assert_allclose(y, expected, atol=1e-12)

    def test_point_injection(self):
        t, y = generate_series(100, noise_std=0.0, seed=0)
        y2, truth = inject_anomalies(t, y, [10, 50], [5.0, -3.0],
                                     kind="point")
        self.assertEqual(truth, {10, 50})
        self.assertAlmostEqual(y2[10], y[10] + 5.0)
        self.assertAlmostEqual(y2[50], y[50] - 3.0)
        self.assertEqual(int(np.count_nonzero(y2 - y)), 2)
        # Original array untouched.
        self.assertTrue(np.array_equal(y, generate_series(
            100, noise_std=0.0, seed=0)[1]))

    def test_contextual_injection_is_plateau(self):
        t, y = generate_series(100, noise_std=0.0, seed=0)
        y2, truth = inject_anomalies(t, y, [20], [4.0], kind="contextual",
                                     plateau_len=5)
        self.assertEqual(truth, {20, 21, 22, 23, 24})
        np.testing.assert_allclose(y2[20:25], y[20:25] + 4.0)

    def test_invalid_inputs_raise(self):
        t, y = generate_series(10, seed=0)
        with self.assertRaises(ValueError):
            inject_anomalies(t, y, [1], [1.0, 2.0])
        with self.assertRaises(ValueError):
            inject_anomalies(t, y, [1], [1.0], kind="weird")
        with self.assertRaises(IndexError):
            inject_anomalies(t, y, [99], [1.0])


class TestPlot(unittest.TestCase):
    def test_plot_series_writes_png(self):
        t, y = generate_series(100, seed=0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "series.png")
            out = plot_series(t, y, flagged=[10, 20], path=path)
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 1000)

    def test_plot_comparison_writes_png(self):
        t, y = generate_series(100, seed=0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "comparison.png")
            out = plot_comparison(t, y, [10], [20], path=path)
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 1000)


class TestCLI(unittest.TestCase):
    def _run_cli(self, *args, cwd):
        project_root = os.path.join(os.path.dirname(__file__), "..")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.abspath(project_root) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        return subprocess.run(
            [sys.executable, "-m", "anomaly_lab.cli", *args],
            cwd=cwd, capture_output=True, text=True, timeout=120, env=env,
        )

    def test_generate_and_detect_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "series.csv")
            r = self._run_cli("generate", "--n", "300", "--seed", "42",
                              "--anomalies", "100,200",
                              "--magnitudes", "8,-6",
                              "--out", csv_path, cwd=d)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(os.path.exists(csv_path))
            with open(csv_path, newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 300)
            self.assertEqual(sum(int(rw["is_anomaly"]) for rw in rows), 2)

            r = self._run_cli("detect", "--input", csv_path,
                              "--method", "zscore", "--threshold", "3.0",
                              cwd=d)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("flagged", r.stdout)

    def test_evaluate_and_plot_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "series.csv")
            png_path = os.path.join(d, "plot.png")
            self._run_cli("generate", "--n", "300", "--seed", "7",
                          "--anomalies", "150", "--magnitudes", "9",
                          "--out", csv_path, cwd=d)
            r = self._run_cli("evaluate", "--input", csv_path,
                              "--method", "zscore", "--threshold", "3.0",
                              cwd=d)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("precision=", r.stdout)
            self.assertIn("recall=", r.stdout)
            r = self._run_cli("plot", "--input", csv_path, "--compare",
                              "--out", png_path, cwd=d)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(os.path.exists(png_path))

    def test_decompose_subcommand(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "series.csv")
            self._run_cli("generate", "--n", "240", "--seed", "1",
                          "--out", csv_path, cwd=d)
            r = self._run_cli("decompose", "--input", csv_path,
                              "--period", "24", cwd=d)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("residual", r.stdout)


if __name__ == "__main__":
    unittest.main()
