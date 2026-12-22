"""Synthetic tests for uncertainty, calibration and selective prediction analysis."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.analyze_coral_statistics import CONDITIONS
from src.analyze_uncertainty import (
    error_detection_metrics,
    expected_calibration_error,
    random_abstention_baseline,
    reliability_bins,
    risk_coverage_curve,
    run_uncertainty_analysis,
    source_subject_max_threshold,
    uncertainty_from_probabilities,
)


def _write_condition_outputs(root: Path, condition_index: int) -> None:
    condition_dir = root / CONDITIONS[condition_index]
    condition_dir.mkdir(parents=True)
    prediction_rows = []
    for subject in range(1, 16):
        predicted = (subject + condition_index) % 4
        true = predicted if subject % 3 else (predicted + 1) % 4
        probs = np.array([0.05, 0.05, 0.05, 0.05])
        probs[predicted] = 0.85
        scores = np.log(probs)
        row = {
            "fold": subject,
            "test_subject": subject,
            "sample_index": subject * 10,
            "session_id": (subject % 3) + 1,
            "true_label": true,
            "predicted_label": predicted,
            "maximum_probability": probs.max(),
            "predictive_entropy": -(probs * np.log(probs)).sum(),
        }
        for coverage in (50, 70, 80, 90, 100):
            row[f"accepted_at_{coverage}pct_training_threshold"] = (subject % 4) < coverage / 25
        for label in range(4):
            row[f"decision_score_class_{label}"] = scores[label]
            row[f"probability_class_{label}"] = probs[label]
        prediction_rows.append(row)
    pd.DataFrame(prediction_rows).to_csv(
        condition_dir / "nested_loso_predictions.csv", index=False
    )

    calibration_rows = []
    for test_subject in range(1, 16):
        for subject in range(1, 16):
            if subject == test_subject:
                continue
            probs = np.array([0.1, 0.1, 0.1, 0.1])
            probs[(subject + condition_index) % 4] = 0.7
            probs /= probs.sum()
            scores = np.log(probs)
            row = {
                "fold": test_subject,
                "outer_test_subject": test_subject,
                "calibration_subject": subject,
                "sample_index": subject * 100 + test_subject,
                "session_id": (subject % 3) + 1,
                "true_label": (subject + test_subject) % 4,
            }
            for label in range(4):
                row[f"decision_score_class_{label}"] = scores[label]
                row[f"raw_probability_class_{label}"] = probs[label]
                row[f"probability_class_{label}"] = probs[label]
            calibration_rows.append(row)
    pd.DataFrame(calibration_rows).to_csv(
        condition_dir / "nested_loso_calibration_predictions.csv", index=False
    )


class TestUncertaintyAnalysis(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_entropy_max_probability_and_margin(self):
        probs = np.array([[0.7, 0.2, 0.1]])
        values = uncertainty_from_probabilities(probs)
        expected_entropy = -(0.7 * np.log(0.7) + 0.2 * np.log(0.2) + 0.1 * np.log(0.1))
        self.assertAlmostEqual(values["predictive_entropy"][0], expected_entropy)
        self.assertAlmostEqual(values["maximum_probability"][0], 0.7)
        self.assertAlmostEqual(values["margin"][0], 0.5)
        self.assertAlmostEqual(values["margin_uncertainty"][0], 0.5)
        self.assertAlmostEqual(values["max_probability_uncertainty"][0], 0.3)

    def test_error_detection_uses_errors_as_positive_class_and_prevalence_baseline(self):
        error = np.array([False, True, False, True])
        uncertainty = np.array([0.1, 0.9, 0.2, 0.8])
        result = error_detection_metrics(error, uncertainty)
        self.assertAlmostEqual(result["auroc"], roc_auc_score(error, uncertainty))
        self.assertAlmostEqual(result["auprc"], average_precision_score(error, uncertainty))
        self.assertAlmostEqual(result["error_prevalence"], 0.5)
        self.assertAlmostEqual(result["no_skill_auprc"], 0.5)

    def test_ece_and_reliability_bins(self):
        probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.4, 0.6]])
        labels = np.array([0, 1, 1, 0])
        bins = reliability_bins(probs, labels, n_bins=2)
        expected = abs(0.5 - np.mean([0.9, 0.6, 0.8, 0.6]))
        self.assertAlmostEqual(expected_calibration_error(probs, labels, n_bins=2), expected)
        self.assertEqual(int(bins["count"].sum()), 4)

    def test_risk_coverage_curve_and_aurc(self):
        curve, aurc = risk_coverage_curve([False, True], [0.1, 0.9])
        np.testing.assert_allclose(curve.coverage, [0.5, 1.0])
        np.testing.assert_allclose(curve.risk, [0.0, 0.5])
        self.assertAlmostEqual(aurc, 0.125)

    def test_random_abstention_is_reproducible_and_has_prevalence_risk(self):
        errors = np.array([False] * 70 + [True] * 30)
        first = random_abstention_baseline(errors, coverages=(0.5,), seed=91, replicates=300)
        second = random_abstention_baseline(errors, coverages=(0.5,), seed=91, replicates=300)
        pd.testing.assert_frame_equal(first, second)
        self.assertAlmostEqual(first.iloc[0].mean_random_risk, 0.3, delta=0.04)
        self.assertAlmostEqual(first.iloc[0].error_prevalence, 0.3)

    def test_subject_grouped_source_threshold_uses_one_score_per_subject(self):
        cal = pd.DataFrame({
            "calibration_subject": [1, 1, 2, 2, 3, 3],
            "u_max": [0.1, 0.9, 0.2, 0.3, 0.4, 0.5],
            "true_label": [0, 1, 2, 3, 0, 1],
        })
        threshold, rank, n_subjects = source_subject_max_threshold(cal, 0.5)
        self.assertEqual(n_subjects, 3)
        self.assertEqual(rank, 2)
        self.assertAlmostEqual(threshold, 0.5)
        changed_labels = cal.assign(true_label=3 - cal.true_label)
        self.assertEqual(source_subject_max_threshold(changed_labels, 0.5), (threshold, rank, n_subjects))

    def test_end_to_end_outputs_include_calibration_and_threshold_analyses(self):
        for index in range(len(CONDITIONS)):
            _write_condition_outputs(self.root, index)
        output = self.root / "uncertainty"
        results = run_uncertainty_analysis(self.root, output, seed=7)
        self.assertEqual(results["per_predictions"].shape[0], 6 * 15)
        self.assertIn("margin_uncertainty", results["per_predictions"].columns)
        self.assertIn("session_id", results["per_predictions"].columns)
        self.assertEqual(len(results["group_thresholds"]), 6 * 15 * 5)
        self.assertEqual(len(results["ece"]), 6 * 2 * 2 * 16)
        self.assertTrue((output / "calibration_reliability_diagrams").is_dir())
        self.assertEqual(len(list((output / "calibration_reliability_diagrams").glob("*.png"))), 12)
        report = (output / "uncertainty_analysis_report.md").read_text(encoding="utf-8")
        self.assertIn("not a formal guarantee", report)
        self.assertIn("source cross-fitted", report)


if __name__ == "__main__":
    unittest.main()
