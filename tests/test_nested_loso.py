"""Synthetic boundary tests for reusable nested subject-grouped LOSO primitives."""

import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.nested_loso import (
    cross_fit_calibration,
    nested_loso,
    nested_parameter_search,
    nested_loso,
    nested_oof_predictions,
    training_uncertainty_thresholds,
)
from src.calibration import UncalibratedSoftmaxCalibrator, GroupSafeSigmoidCalibrator
from src.channel_selection import select_random_channels, select_variance_channels
from src.channel_features import physical_channel_feature_indices


class TestNestedLOSO(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(910)
        self.groups = np.repeat(np.arange(1, 16), 8)
        self.y = np.tile(np.arange(4), 30)
        self.X = rng.normal(size=(len(self.y), 20))
        self.X[:, 0] += self.y * 0.4
        self.meta = pd.DataFrame({"subject_id": self.groups})
        self.selector_calls = []

    def _selector(self, X, y, metadata):
        subjects = tuple(sorted(metadata.subject_id.unique()))
        self.selector_calls.append(subjects)
        return [0, 1, 2, 3]

    @staticmethod
    def _fit_predict(Xtr, ytr, Xva, params):
        model = make_pipeline(StandardScaler(), LinearSVC(C=params["C"], random_state=1))
        model.fit(Xtr, ytr)
        return model.predict(Xva)

    def test_outer_subjects_held_out_exactly_once(self):
        results = nested_loso(self.X, self.y, self.meta, [{"C": 0.1}], self._selector,
                              self._fit_predict, score=accuracy_score, n_inner_splits=3,
                              representation="channel_level")
        self.assertEqual([r.test_subject for r in results], list(range(1, 16)))
        self.assertEqual(len({r.test_subject for r in results}), 15)
        for result in results:
            self.assertEqual(len(result.y_true), 8)
            self.assertEqual(len(result.selected_channels), 4)

    def test_inner_selector_excludes_each_validation_subject(self):
        nested_loso(self.X, self.y, self.meta, [{"C": 0.1}], self._selector,
                    self._fit_predict, score=accuracy_score, n_inner_splits=3,
                    representation="channel_level")
        self.assertGreaterEqual(len(self.selector_calls), 15 * 3)
        for audit_subjects in self.selector_calls:
            self.assertLess(len(audit_subjects), 15)

    def test_outer_test_labels_do_not_change_that_fold_choices(self):
        original = nested_loso(self.X, self.y, self.meta, [{"C": 0.01}, {"C": 1.0}],
                               self._selector, self._fit_predict,
                               score=accuracy_score, n_inner_splits=3,
                               representation="channel_level")
        changed_y = self.y.copy()
        changed_y[self.groups == 7] = (changed_y[self.groups == 7] + 1) % 4
        changed = nested_loso(self.X, changed_y, self.meta, [{"C": 0.01}, {"C": 1.0}],
                              self._selector, self._fit_predict,
                              score=accuracy_score, n_inner_splits=3,
                              representation="channel_level")
        a, b = original[6], changed[6]
        self.assertEqual(a.selected_channels, b.selected_channels)
        self.assertEqual(a.best_params, b.best_params)
        np.testing.assert_array_equal(a.y_pred, b.y_pred)

    def test_scaler_fit_is_confined_to_inner_training_rows(self):
        observed = []
        def fit_predict(Xtr, ytr, Xva, params):
            scaler = StandardScaler().fit(Xtr)
            observed.append((scaler.mean_.copy(), Xtr.mean(axis=0).copy()))
            return np.zeros(len(Xva), dtype=int)
        nested_loso(self.X, self.y, self.meta, [{"C": 0.1}], self._selector,
                    fit_predict, score=accuracy_score, n_inner_splits=3,
                    representation="channel_level")
        self.assertTrue(observed)
        for fitted_mean, train_mean in observed:
            np.testing.assert_allclose(fitted_mean, train_mean)

    def test_calibration_and_thresholds_are_subject_cross_fitted(self):
        scores = np.zeros((len(self.y), 4), dtype=float)
        scores[np.arange(len(self.y)), self.y] = 1.5
        probs_a, audits_a = cross_fit_calibration(
            scores, self.y, self.groups, UncalibratedSoftmaxCalibrator, n_splits=3)
        changed_y = self.y.copy()
        changed_y[self.groups == 4] = (changed_y[self.groups == 4] + 1) % 4
        probs_b, audits_b = cross_fit_calibration(
            scores, changed_y, self.groups, UncalibratedSoftmaxCalibrator, n_splits=3)
        np.testing.assert_allclose(probs_a[self.groups == 4], probs_b[self.groups == 4])
        self.assertEqual(audits_a, audits_b)
        thresholds_a = training_uncertainty_thresholds(probs_a, [0.5, 0.8, 1.0])
        thresholds_b = training_uncertainty_thresholds(probs_b, [0.5, 0.8, 1.0])
        self.assertEqual(thresholds_a, thresholds_b)

    def test_group_safe_sigmoid_calibrator_probabilities(self):
        scores = np.random.default_rng(8).normal(size=(80, 4))
        labels = np.tile(np.arange(4), 20)
        calibrator = GroupSafeSigmoidCalibrator().fit(scores, labels)
        probabilities = calibrator.predict_proba(scores[:12])
        self.assertEqual(probabilities.shape, (12, 4))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_coral_target_labels_cannot_enter_adaptation_callback(self):
        calls = []
        def feature_only_adaptation(Xtr, ytr, Xtarget, params):
            calls.append((Xtarget.copy(), ytr.copy()))
            # Mimics unsupervised covariance alignment: callback has no y_target argument.
            return np.zeros(len(Xtarget), dtype=int)
        nested_loso(self.X, self.y, self.meta, [{"reg": 1.0}], self._selector,
                    feature_only_adaptation, score=accuracy_score, n_inner_splits=3,
                    representation="channel_level")
        self.assertTrue(calls)
        self.assertEqual(len(calls[0]), 2)

    def test_nested_oof_predictions_exclude_scored_subject_from_selection(self):
        from src.nested_loso import nested_oof_predictions
        scores, audit = nested_oof_predictions(
            self.X, self.y, self.meta, self._selector, self._fit_predict,
            {"C": 0.1}, n_splits=3, representation="channel_level",
        )
        self.assertEqual(len(scores), len(self.y))
        self.assertEqual(len(audit), 3)
        for split in audit:
            self.assertTrue(set(split["train_subjects"]).isdisjoint(split["scored_subjects"]))

    def test_corrected_runner_refuses_to_overwrite_existing_results(self):
        from pathlib import Path
        from unittest.mock import patch
        from src.evaluate_nested_loso import assert_output_paths_available
        with patch.object(Path, "exists", return_value=True):
            with self.assertRaises(FileExistsError):
                assert_output_paths_available(Path("historical-results"))

    def test_ambiguous_feature_representation_requires_explicit_builder(self):
        groups = np.repeat(np.arange(5), 4)
        meta = pd.DataFrame({"subject_id": groups})
        X = np.zeros((len(groups), 20))
        y = np.tile(np.arange(4), 5)
        with self.assertRaisesRegex(ValueError, "feature_builder is required"):
            nested_parameter_search(
                X, y, meta, [{"p": 1}], self._selector, self._fit_predict,
                score=accuracy_score, n_splits=2,
            )
        # Explicit channel-level matrices remain supported.
        nested_parameter_search(
            X, y, meta, [{"C": 0.1}], self._selector, self._fit_predict,
            score=accuracy_score, n_splits=2, representation="channel_level",
        )

    def test_mistake2_selector_api_remains_usable(self):
        X = np.random.default_rng(2).normal(size=(40, 310))
        selected, _ = select_variance_channels(X, budget=8)
        self.assertEqual(len(selected), 8)
        a = select_random_channels(8, seed=11)
        b = select_random_channels(8, seed=11)
        self.assertEqual(a, b)

    def test_corrected_runner_exposes_selector_budget_and_subject_guard(self):
        from src.evaluate_nested_loso import _make_fold_selector, validate_seed_iv_inputs
        X = np.zeros((30, 310))
        metadata = pd.DataFrame({
            "subject_id": np.repeat(np.arange(1, 16), 2),
            "session_id": np.tile([1, 2], 15),
        })
        validate_seed_iv_inputs(X, metadata)
        with self.assertRaises(ValueError):
            validate_seed_iv_inputs(X, metadata[metadata.subject_id != 15])
        callback = lambda Xs, ys, meta: list(range(16))
        selector = _make_fold_selector("custom", 16, 42, fold=1, callback=callback)
        self.assertEqual(len(selector(X, np.zeros(len(X)), metadata)), 16)
        with self.assertRaises(ValueError):
            _make_fold_selector("custom", 16, 42, fold=1,
                                callback=lambda Xs, ys, meta: [0])(
                X, np.zeros(len(X)), metadata
            )

    def test_physical_channel_feature_expansion_all_required_budgets(self):
        for budget, width in ((16, 80), (32, 160), (62, 310)):
            selected = list(range(62 - budget, 62))
            indices = physical_channel_feature_indices(selected, 310)
            self.assertEqual(len(indices), width)
            expected = [channel * 5 + band for channel in selected for band in range(5)]
            np.testing.assert_array_equal(indices, expected)

    def test_different_channels_map_to_their_own_five_bands(self):
        X = np.arange(3 * 310).reshape(3, 310)
        selected = [9, 2, 40]
        indices = physical_channel_feature_indices(selected, X.shape[1])
        expected = np.array([10, 11, 12, 13, 14, 45, 46, 47, 48, 49,
                             200, 201, 202, 203, 204])
        np.testing.assert_array_equal(indices, expected)
        np.testing.assert_array_equal(X[:, indices], X[:, expected])

    def test_inner_calibration_and_outer_fit_share_expansion(self):
        rng = np.random.default_rng(55)
        X = rng.normal(size=(30, 310))
        y = np.tile(np.arange(3), 10)
        groups = np.repeat(np.arange(1, 6), 6)
        metadata = pd.DataFrame({"subject_id": groups})
        selected = list(range(16))
        selector = lambda Xs, ys, meta: selected
        builder = lambda channels: physical_channel_feature_indices(channels, 310)
        observed = []

        def fit_predict(Xtr, ytr, Xva, params):
            observed.append((Xtr.shape[1], Xva.shape[1]))
            return np.zeros(len(Xva), dtype=int)

        _, inner_audit = nested_parameter_search(
            X, y, metadata, [{"p": 1}], selector, fit_predict,
            score=accuracy_score, n_splits=2, feature_builder=builder,
        )
        self.assertEqual({width for pair in observed for width in pair}, {80})
        self.assertTrue(all(len(row["feature_indices"]) == 80 for row in inner_audit))

        # The same nested search primitive is used for each source-only calibration
        # training partition; verify it receives the exact same feature map.
        observed.clear()
        _, calibration_audit = nested_parameter_search(
            X[:24], y[:24], metadata.iloc[:24].reset_index(drop=True),
            [{"p": 1}], selector, fit_predict, score=accuracy_score,
            n_splits=2, feature_builder=builder,
        )
        self.assertEqual({width for pair in observed for width in pair}, {80})
        self.assertTrue(all(row["feature_indices"] ==
                            physical_channel_feature_indices(selected, 310).tolist()
                            for row in calibration_audit))

        observed.clear()
        nested_loso(X, y, metadata, [{"p": 1}], selector, fit_predict,
                    score=accuracy_score, n_inner_splits=2, feature_builder=builder)
        self.assertEqual({width for pair in observed for width in pair}, {80})

        # Mistake 2 selectors retain their existing physical-index callback API.
        variance_selector = lambda Xs, ys, meta: select_variance_channels(Xs, 16)[0]
        observed.clear()
        nested_parameter_search(
            X, y, metadata, [{"p": 1}], variance_selector, fit_predict,
            score=accuracy_score, n_splits=2, feature_builder=builder,
        )
        self.assertEqual({width for pair in observed for width in pair}, {80})


if __name__ == "__main__":
    unittest.main()
