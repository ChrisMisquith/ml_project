"""Synthetic tests for subject-level statistical analysis of CORAL conditions."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.analyze_coral_statistics import (
    CONDITIONS,
    METRICS,
    exact_wilcoxon_signed_rank,
    holm_adjust,
    load_subject_metrics,
    paired_wilcoxon_results,
    plot_per_subject_metrics,
    run_statistical_analysis,
    session_protocol_text,
    subject_level_t_confidence_intervals,
)


def _synthetic_frame(condition_index=0, shuffled=False):
    subjects = np.arange(1, 16)
    frame = pd.DataFrame({
        "test_subject": subjects,
        "accuracy": 0.50 + subjects * 0.01 + condition_index * 0.002,
        "balanced_accuracy": 0.45 + subjects * 0.012 + condition_index * 0.001,
        "macro_f1": 0.40 + subjects * 0.013 + condition_index * 0.0015,
    })
    if shuffled:
        frame = frame.sample(frac=1.0, random_state=condition_index + 12).reset_index(drop=True)
    return frame


class TestCoralStatistics(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.root = Path(self.temp.name)
        self.metrics = {
            condition: _synthetic_frame(i, shuffled=(i % 2 == 1)).assign(
                _subject_key=lambda frame: frame.test_subject.map(str)
            )
            for i, condition in enumerate(CONDITIONS)
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_subject_pairing_ignores_csv_row_order(self):
        results = paired_wilcoxon_results(self.metrics)
        row = results.query(
            "condition_a == 'no_adaptation' and condition_b == 'target_only_zscoring' "
            "and metric == 'accuracy'"
        ).iloc[0]
        ordered = self.metrics["no_adaptation"].set_index("_subject_key").sort_index()
        other = self.metrics["target_only_zscoring"].set_index("_subject_key").reindex(ordered.index)
        expected = exact_wilcoxon_signed_rank(
            ordered.accuracy.to_numpy() - other.accuracy.to_numpy()
        )
        self.assertEqual(row.n_subjects, 15)
        self.assertAlmostEqual(row.wilcoxon_statistic, expected[0])
        self.assertAlmostEqual(row.p_value_raw, expected[1])

    def test_wilcoxon_output_and_holm_correction(self):
        result = paired_wilcoxon_results(self.metrics)
        self.assertEqual(len(result), 15 * 3)
        self.assertTrue(((result.p_value_raw >= 0) & (result.p_value_raw <= 1)).all())
        expected = holm_adjust(result.p_value_raw.to_numpy())
        np.testing.assert_allclose(result.p_value_holm.to_numpy(), expected)
        self.assertTrue((result.p_value_holm >= result.p_value_raw).all())
        order = np.argsort(result.p_value_raw.to_numpy(), kind="stable")
        self.assertTrue(np.all(np.diff(result.p_value_holm.to_numpy()[order]) >= -1e-15))
        self.assertTrue((result.p_value_holm <= 1.0).all())

    def test_holm_known_values_and_ties(self):
        actual = holm_adjust([0.01, 0.04, 0.03, 0.002])
        np.testing.assert_allclose(actual, [0.03, 0.06, 0.06, 0.008])
        statistic, p_value = exact_wilcoxon_signed_rank([1.0, 1.0, 1.0, -1.0, 0.0])
        self.assertEqual(statistic, 2.5)
        self.assertAlmostEqual(p_value, 0.625)
        self.assertEqual(exact_wilcoxon_signed_rank([0.0, 0.0]), (0.0, 1.0))

    def test_subject_level_t_confidence_interval(self):
        result = subject_level_t_confidence_intervals(self.metrics)
        row = result.query("condition == 'no_adaptation' and metric == 'accuracy'").iloc[0]
        values = self.metrics["no_adaptation"].accuracy.to_numpy()
        mean = values.mean()
        half = t.ppf(0.975, 14) * values.std(ddof=1) / np.sqrt(15)
        self.assertEqual(row.n_subjects, 15)
        self.assertAlmostEqual(row["mean"], mean)
        self.assertAlmostEqual(row.ci_lower, mean - half)
        self.assertAlmostEqual(row.ci_upper, mean + half)

    def test_missing_subject_is_rejected_before_pairing(self):
        root = self.root / "experiment"
        for i, condition in enumerate(CONDITIONS):
            frame = _synthetic_frame(i)
            if condition == "full_coral":
                frame = frame[frame.test_subject != 15]
            path = root / condition
            path.mkdir(parents=True)
            frame.to_csv(path / "nested_loso_subject_metrics.csv", index=False)
        with self.assertRaisesRegex(ValueError, "incorrect held-out subject IDs"):
            load_subject_metrics(root)

    def _write_all_conditions(self, root, mutate=None, omit_condition=None):
        for i, condition in enumerate(CONDITIONS):
            if condition == omit_condition:
                continue
            frame = _synthetic_frame(i)
            if mutate is not None:
                frame = mutate(condition, frame)
            path = root / condition
            path.mkdir(parents=True)
            frame.to_csv(path / "nested_loso_subject_metrics.csv", index=False)

    def test_null_subject_id_is_rejected(self):
        root = self.root / "null_subject"
        def mutate(condition, frame):
            if condition == "full_coral":
                frame.loc[frame.index[0], "test_subject"] = np.nan
            return frame
        self._write_all_conditions(root, mutate)
        with self.assertRaisesRegex(ValueError, "null held-out subject IDs"):
            load_subject_metrics(root)

    def test_duplicate_subject_id_is_rejected(self):
        root = self.root / "duplicate_subject"
        def mutate(condition, frame):
            if condition == "full_coral":
                frame.loc[frame.index[1], "test_subject"] = frame.loc[frame.index[0], "test_subject"]
            return frame
        self._write_all_conditions(root, mutate)
        with self.assertRaisesRegex(ValueError, "duplicate held-out subjects"):
            load_subject_metrics(root)

    def test_extra_or_incorrect_subject_id_is_rejected(self):
        root = self.root / "incorrect_subject"
        def mutate(condition, frame):
            if condition == "full_coral":
                frame.loc[frame.index[0], "test_subject"] = 16
            return frame
        self._write_all_conditions(root, mutate)
        with self.assertRaisesRegex(ValueError, "incorrect held-out subject IDs"):
            load_subject_metrics(root)

    def test_missing_condition_file_is_rejected(self):
        root = self.root / "missing_condition"
        self._write_all_conditions(root, omit_condition="full_coral")
        with self.assertRaisesRegex(FileNotFoundError, "Missing subject metrics for full_coral"):
            load_subject_metrics(root)

    def test_confidence_intervals_keep_out_of_range_bounds_and_flags(self):
        metrics = {name: frame.copy() for name, frame in self.metrics.items()}
        metrics["no_adaptation"]["accuracy"] = [0.0] * 14 + [0.1]
        metrics["target_only_zscoring"]["accuracy"] = [1.0] * 14 + [0.9]
        intervals = subject_level_t_confidence_intervals(metrics)
        low = intervals.query("condition == 'no_adaptation' and metric == 'accuracy'").iloc[0]
        high = intervals.query("condition == 'target_only_zscoring' and metric == 'accuracy'").iloc[0]
        self.assertLess(low.ci_lower, 0.0)
        self.assertTrue(low.ci_below_zero)
        self.assertTrue(low.ci_outside_unit_interval)
        self.assertGreater(high.ci_upper, 1.0)
        self.assertTrue(high.ci_above_one)
        self.assertTrue(high.ci_outside_unit_interval)

    def test_plots_and_reports_are_created(self):
        paths = plot_per_subject_metrics(self.metrics, self.root)
        self.assertEqual(len(paths), 3)
        self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in paths))
        self.assertIn("pooled", session_protocol_text())
        self.assertIn("session IDs", session_protocol_text())

    def test_end_to_end_synthetic_report_outputs_and_overwrite_guard(self):
        experiment = self.root / "experiment"
        for i, condition in enumerate(CONDITIONS):
            path = experiment / condition
            path.mkdir(parents=True)
            frame = _synthetic_frame(i, shuffled=(i % 2 == 1))
            if condition == "no_adaptation":
                frame["accuracy"] = [0.0] * 14 + [0.1]
            if condition == "target_only_zscoring":
                frame["accuracy"] = [1.0] * 14 + [0.9]
            frame.to_csv(
                path / "nested_loso_subject_metrics.csv", index=False
            )
        output = self.root / "analysis"
        frames = run_statistical_analysis(experiment, output)
        self.assertEqual(len(frames["paired_tests"]), 45)
        self.assertEqual(len(frames["confidence_intervals"]), 18)
        expected_files = {
            "coral_paired_wilcoxon_holm.csv",
            "coral_subject_metric_confidence_intervals.csv",
            "coral_accuracy_per_subject.png",
            "coral_balanced_accuracy_per_subject.png",
            "coral_macro_f1_per_subject.png",
            "coral_session_handling_protocol.md",
            "coral_statistical_analysis_report.md",
        }
        self.assertEqual({path.name for path in output.iterdir()}, expected_files)
        report = (output / "coral_statistical_analysis_report.md").read_text(encoding="utf-8")
        self.assertIn("WARNING:", report)
        self.assertIn("no_adaptation/accuracy", report)
        self.assertIn("target_only_zscoring/accuracy", report)
        with self.assertRaises(FileExistsError):
            run_statistical_analysis(experiment, output)


if __name__ == "__main__":
    unittest.main()
