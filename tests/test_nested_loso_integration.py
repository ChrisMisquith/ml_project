"""Synthetic integration coverage for the corrected nested LOSO runner."""

import json
import contextlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.data_loader import load_config
import src.evaluate_nested_loso as runner


def _dataset(y_override=None):
    rng = np.random.default_rng(112)
    groups = np.repeat(np.arange(1, 16), 4)
    y = np.tile(np.arange(4), 15) if y_override is None else np.asarray(y_override)
    X = rng.normal(size=(len(y), 310))
    X[:, 309] = groups
    metadata = pd.DataFrame({"subject_id": groups,
                             "session_id": np.tile([1, 1, 2, 2], 15)})
    return SimpleNamespace(X=X, y=y, metadata=metadata,
                           channels=[f"ch{i}" for i in range(62)])


class TestNestedLOSOIntegration(unittest.TestCase):
    def setUp(self):
        self.dataset = _dataset()
        self.selector_seen = []
        self.saved = {}

    def _selector_result(self, X, y, metadata, budget, **kwargs):
        self.selector_seen.append(tuple(sorted(metadata.subject_id.unique())))
        channels = list(range(budget))
        return channels, np.zeros(62)

    def test_configured_coral_classifier_and_grid_match_runner(self):
        config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
        declared = config["coral_comparison"]
        runner_c_values = sorted({float(params["C"]) for params in runner.PARAMETER_GRID})
        self.assertEqual(declared["classifier"], runner.LinearSVC.__name__)
        self.assertEqual([float(value) for value in declared["c_values"]], runner_c_values)

    @staticmethod
    def _scores(X_train, y_train, X_target, params, **kwargs):
        # Deliberately has no target-label argument; the synthetic target score is
        # determined only by target features and a source-fit API.
        return np.column_stack([X_target[:, i] for i in range(4)])

    def _patch_runner(self):
        fake = self._selector_result
        def fake_variance(X, budget):
            self.selector_seen.append(tuple(sorted(np.unique(X[:, 309]).astype(int))))
            return list(range(budget)), np.zeros(62)
        def fake_anova(X, y, budget):
            self.selector_seen.append(tuple(sorted(np.unique(X[:, 309]).astype(int))))
            return list(range(budget)), np.zeros(62)
        return (
            patch.object(runner, "load_seed_iv_dataset", return_value=self.dataset),
            patch.object(runner, "select_predictive_importance_channels", side_effect=fake),
            patch.object(runner, "select_stability_aware_channels", side_effect=fake),
            patch.object(runner, "select_variance_channels", side_effect=fake_variance),
            patch.object(runner, "select_anova_channels", side_effect=fake_anova),
            patch.object(runner, "coral_decision_scores", side_effect=self._scores),
            patch.object(Path, "exists", return_value=False),
            patch.object(Path, "mkdir"),
            patch.object(Path, "write_text"),
            patch.object(pd.DataFrame, "to_csv", autospec=True,
                         side_effect=lambda frame, path, **kwargs: self.saved.__setitem__(str(path), frame.copy())),
        )

    def test_all_selector_conditions_and_budgets_through_full_runner(self):
        methods = ("all_62", "random", "predictive_importance", "stability_aware", "variance", "anova")
        budgets = (8, 16, 32, 48, 62)
        with contextlib.redirect_stdout(io.StringIO()), \
             self._patch_runner()[0] as p0, self._patch_runner()[1] as p1, \
             self._patch_runner()[2] as p2, self._patch_runner()[3] as p3, \
             self._patch_runner()[4] as p4, self._patch_runner()[5] as p5, \
             self._patch_runner()[6] as p6, self._patch_runner()[7] as p7, \
             self._patch_runner()[8] as p8, self._patch_runner()[9] as p9:
            for method in methods:
                applicable = (62,) if method == "all_62" else budgets
                for budget in applicable:
                    self.selector_seen.clear()
                    frames = runner._run_corrected_nested_loso_once(
                        "unused", Path(f"synthetic-{method}-{budget}"), 2, 2, 17,
                        method, None, budget, method, 1,
                        (0.5, 0.8, 1.0), True, "T->S", "tikhonov", (0.5, 1.0), "coral",
                        dataset=self.dataset,
                    )
                    self.assertEqual(len(frames["fold_metrics"]), 15)
                    self.assertTrue((frames["channel_selections"].n_channels == budget).all())
                    self.assertTrue((frames["channel_selections"].selection_seed.notna()).all())
                    if method in {"all_62", "random"}:
                        self.assertEqual(self.selector_seen, [])
                        if method == "random":
                            self.assertEqual(frames["channel_selections"].selection_seed.nunique(), 15)
                    else:
                        self.assertEqual(len(self.selector_seen), 15 * (2 + 2 * 2 + 2 + 1))
                    self.assertTrue(all(len(set(subjects)) <= 14 for subjects in self.selector_seen))
                    for audit_text in frames["hyperparameter_choices"].inner_scores:
                        records = json.loads(audit_text)
                        for record in records:
                            self.assertTrue(set(record["train_subjects"]).isdisjoint(
                                record["validation_subjects"]))
                            self.assertEqual(len(record["feature_indices"]), budget * 5)
                            self.assertIsNotNone(record["selector_seed"])
                    for audit_text in frames["calibration_metrics"].selector_audit:
                        for record in json.loads(audit_text):
                            self.assertTrue(set(record["fit_subjects"]).isdisjoint(
                                record["scored_subjects"]))

    def test_random_seeds_are_independent_reproducible_and_replicate_specific(self):
        seed_args = (82, 4, "inner_1", 32)
        seeds = [runner._derive_split_seed(*seed_args, rep, [1, 2, 3]) for rep in range(1, 11)]
        self.assertEqual(len(set(seeds)), 10)
        self.assertEqual(seeds, [runner._derive_split_seed(*seed_args, rep, [1, 2, 3])
                                 for rep in range(1, 11)])
        self.assertNotEqual(seeds[0], runner._derive_split_seed(82, 5, "inner_1", 32, 1, [1, 2, 3]))
        self.assertNotEqual(seeds[0], runner._derive_split_seed(82, 4, "inner_1", 32, 1, [1, 2, 4]))
        random_selector = runner._make_fold_selector("random", 32, 82, 4, 1, "inner_1")
        X = np.zeros((12, 310)); y = np.tile(np.arange(4), 3)
        meta = pd.DataFrame({"subject_id": np.repeat([1, 2, 3], 4)})
        a, b = random_selector(X, y, meta), random_selector(X, y, meta)
        self.assertEqual(a, b)
        self.assertEqual(random_selector.last_seed, seeds[0])

    def test_outer_label_perturbation_target_label_independence_and_csv_metrics(self):
        calibration_schemas = []
        original_cross_fit = runner.cross_fit_calibration

        def tracked_cross_fit(scores, labels, groups, *args, **kwargs):
            calibration_schemas.append((
                tuple(scores.shape), runner.outer_training_class_order(labels),
                tuple(sorted(np.unique(groups).tolist())),
            ))
            return original_cross_fit(scores, labels, groups, *args, **kwargs)

        with contextlib.redirect_stdout(io.StringIO()), \
             patch.object(runner, "cross_fit_calibration", side_effect=tracked_cross_fit), \
             self._patch_runner()[0] as p0, self._patch_runner()[1] as p1, \
             self._patch_runner()[2] as p2, self._patch_runner()[3] as p3, \
             self._patch_runner()[4] as p4, self._patch_runner()[5] as p5, \
             self._patch_runner()[6] as p6, self._patch_runner()[7] as p7, \
             self._patch_runner()[8] as p8, self._patch_runner()[9] as p9:
            baseline = runner.run_corrected_nested_loso(
                output_dir=Path("synthetic-base"), selector_method="all_62", channel_budget=62,
                inner_splits=2, calibration_splits=2, seed=29,
            )
            changed = self.dataset.y.copy()
            changed[self.dataset.metadata.subject_id.to_numpy() == 15] = (
                changed[self.dataset.metadata.subject_id.to_numpy() == 15] + 1
            ) % 4
            runner.load_seed_iv_dataset.return_value = _dataset(changed)
            perturbed = runner.run_corrected_nested_loso(
                output_dir=Path("synthetic-changed"), selector_method="all_62", channel_budget=62,
                inner_splits=2, calibration_splits=2, seed=29,
            )
            b = baseline["predictions"].query("test_subject == 15").sort_values("sample_index")
            c = perturbed["predictions"].query("test_subject == 15").sort_values("sample_index")
            for column in ["predicted_label", "u_max", "maximum_probability", "predictive_entropy",
                           "decision_score_class_0", "probability_class_0",
                           "accepted_at_50pct_training_threshold"]:
                np.testing.assert_allclose(b[column], c[column])
            baseline_cal = baseline["calibration_metrics"].query("test_subject == 15").iloc[0]
            changed_cal = perturbed["calibration_metrics"].query("test_subject == 15").iloc[0]
            self.assertEqual(baseline_cal.thresholds, changed_cal.thresholds)
            self.assertEqual(baseline_cal.temperature, changed_cal.temperature)
            # The fold holding subject 15 has the same source subjects in both
            # runs, and its calibration schema is derived from those source labels.
            baseline_schema = [row for row in calibration_schemas if 15 not in row[2]][0]
            changed_schema = [row for row in calibration_schemas if 15 not in row[2]][1]
            self.assertEqual(baseline_schema, changed_schema)
            self.assertEqual(baseline_schema[0][1], len(runner.SEED_IV_CLASS_LABELS))
            self.assertEqual(baseline_schema[1], runner.SEED_IV_CLASS_LABELS)
            base_choice = baseline["hyperparameter_choices"].query("test_subject == 15").iloc[0]
            changed_choice = perturbed["hyperparameter_choices"].query("test_subject == 15").iloc[0]
            self.assertEqual(base_choice.C, changed_choice.C)
            self.assertEqual(base_choice.coral_lambda, changed_choice.coral_lambda)
            subject = baseline["subject_metrics"]
            self.assertTrue({"test_subject", "fold", "accuracy", "balanced_accuracy", "macro_f1",
                             "sample_count", "coverage_50", "selective_accuracy_50"}.issubset(subject.columns))
            pred = baseline["predictions"]
            for _, row in subject.iterrows():
                scored = pred[pred.test_subject == row.test_subject]
                self.assertEqual(row.sample_count, len(scored))
                self.assertAlmostEqual(row.accuracy,
                                       float(np.mean(scored.true_label == scored.predicted_label)))
                self.assertAlmostEqual(row.balanced_accuracy, balanced_accuracy_score(
                    scored.true_label, scored.predicted_label))
                self.assertAlmostEqual(row.macro_f1, f1_score(
                    scored.true_label, scored.predicted_label, average="macro", zero_division=0))
                accepted = scored.accepted_at_50pct_training_threshold.to_numpy(dtype=bool)
                self.assertAlmostEqual(row.coverage_50, float(np.mean(accepted)))
                expected_selective = (float(np.mean(scored.loc[accepted, "true_label"] ==
                                                     scored.loc[accepted, "predicted_label"]))
                                      if np.any(accepted) else np.nan)
                if np.isnan(expected_selective):
                    self.assertTrue(np.isnan(row.selective_accuracy_50))
                else:
                    self.assertAlmostEqual(row.selective_accuracy_50, expected_selective)
            saved_prediction_frames = [frame for path, frame in self.saved.items()
                                       if path.endswith("nested_loso_predictions.csv")]
            self.assertTrue(saved_prediction_frames)
            self.assertIn("decision_score_class_0", saved_prediction_frames[-1].columns)
            self.assertIn("probability_class_3", saved_prediction_frames[-1].columns)

    def test_random_wrapper_requires_and_records_all_replicates(self):
        fake = {
            "predictions": pd.DataFrame({"random_replicate": [1]}),
            "fold_metrics": pd.DataFrame({"random_replicate": [1]}),
            "subject_metrics": pd.DataFrame({"random_replicate": [1]}),
            "hyperparameter_choices": pd.DataFrame({"random_replicate": [1]}),
            "channel_selections": pd.DataFrame({"random_replicate": [1]}),
            "calibration_metrics": pd.DataFrame({"random_replicate": [1]}),
        }
        calls = []
        def fake_once(*args, **kwargs):
            calls.append(args[9])
            return {key: frame.assign(random_replicate=calls[-1]) for key, frame in fake.items()}
        with patch.object(runner, "load_seed_iv_dataset", return_value=self.dataset), \
             patch.object(runner, "_run_corrected_nested_loso_once", side_effect=fake_once), \
             patch.object(runner, "assert_output_paths_available"), \
             patch.object(Path, "mkdir"), patch.object(Path, "write_text"), \
             patch.object(Path, "exists", return_value=False), \
             patch.object(pd.DataFrame, "to_csv"):
            result = runner.run_corrected_nested_loso(
                output_dir=Path("synthetic-random-replicates"), selector_method="random",
                channel_budget=16, random_replicates=10,
            )
        self.assertEqual(calls, list(range(1, 11)))
        self.assertEqual(set(result["channel_selections"].random_replicate), set(range(1, 11)))

    def test_supported_coral_configuration_and_rejects_unsupported(self):
        rng = np.random.default_rng(4)
        Xs = rng.normal(size=(40, 8)); Xt = rng.normal(size=(12, 8))
        y = np.tile(np.arange(4), 10)
        params = {"C": 0.001, "coral_lambda": 1.0}
        for direction in ("T->S", "S->T"):
            for estimator in ("tikhonov", "oas", "ledoit_wolf"):
                scores = runner.coral_decision_scores(
                    Xs, y, Xt, params, direction=direction,
                    covariance_estimator=estimator, adaptation_mode="coral")
                self.assertEqual(scores.shape, (len(Xt), 4))
        scores = runner.coral_decision_scores(
            Xs, y, Xt, params, adaptation_mode="none")
        self.assertEqual(scores.shape, (len(Xt), 4))
        with self.assertRaisesRegex(ValueError, "Supported adaptation_mode"):
            runner.coral_decision_scores(Xs, y, Xt, params, adaptation_mode="conditional")

    def test_sessionwise_coral_matches_independent_unlabelled_session_alignment(self):
        rng = np.random.default_rng(921)
        source = rng.normal(size=(80, 5))
        target = rng.normal(size=(24, 5))
        target[:12] += 2.0
        target[12:] -= 1.5
        y = np.tile(np.arange(4), 20)
        sessions = np.repeat([1, 2], 12)
        params = {"C": 0.001, "coral_lambda": 0.1}
        sessionwise = runner.coral_decision_scores(
            source, y, target, params, alignment_scope="sessionwise",
            target_session_ids=sessions,
        )
        expected = np.empty_like(sessionwise)
        for session_id in (1, 2):
            mask = sessions == session_id
            expected[mask] = runner.coral_decision_scores(
                source, y, target[mask], params, alignment_scope="pooled")
        np.testing.assert_allclose(sessionwise, expected)
        with self.assertRaisesRegex(ValueError, "one target_session_id per target row"):
            runner.coral_decision_scores(
                source, y, target, params, alignment_scope="sessionwise",
                target_session_ids=sessions[:-1],
            )

    def test_sessionwise_runner_passes_session_ids_without_target_labels(self):
        calls = []

        def scores_with_audit(X_train, y_train, X_target, params, **kwargs):
            calls.append(kwargs.copy())
            return self._scores(X_train, y_train, X_target, params)

        with contextlib.redirect_stdout(io.StringIO()), \
             self._patch_runner()[0] as p0, self._patch_runner()[1] as p1, \
             self._patch_runner()[2] as p2, self._patch_runner()[3] as p3, \
             self._patch_runner()[4] as p4, self._patch_runner()[6] as p6, \
             self._patch_runner()[7] as p7, self._patch_runner()[8] as p8, \
             self._patch_runner()[9] as p9, \
             patch.object(runner, "coral_decision_scores", side_effect=scores_with_audit):
            result = runner._run_corrected_nested_loso_once(
                "unused", Path("synthetic-sessionwise"), 2, 2, 7,
                "all_62", None, 62, "all_62", 0, (0.5,), True,
                "T->S", "tikhonov", (0.1,), "coral",
                alignment_scope="sessionwise", dataset=self.dataset,
            )
        self.assertEqual(len(result["fold_metrics"]), 15)
        self.assertTrue(any(call.get("target_session_ids") is not None for call in calls))
        self.assertIn("session_id", result["predictions"].columns)
        for prediction in result["predictions"].itertuples():
            expected_session = self.dataset.metadata.iloc[prediction.sample_index].session_id
            self.assertEqual(prediction.session_id, expected_session)
        for call in calls:
            self.assertNotIn("target_labels", call)

    def test_alignment_transforms_have_the_declared_effects(self):
        rng = np.random.default_rng(2026)
        source = rng.normal(loc=1.5, scale=2.0, size=(500, 6))
        target = rng.normal(loc=-2.0, scale=0.7, size=(700, 6))
        unchanged = runner.align_target_features(source, target, "none")
        np.testing.assert_array_equal(unchanged, target)

        mean_aligned = runner.align_target_features(source, target, "mean_only")
        np.testing.assert_allclose(mean_aligned.mean(axis=0), source.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(np.cov(mean_aligned, rowvar=False),
                                   np.cov(target, rowvar=False), atol=1e-12)

        covariance_aligned = runner.align_target_features(
            source, target, "covariance_only", regularization=0.0)
        np.testing.assert_allclose(covariance_aligned.mean(axis=0), target.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(np.cov(covariance_aligned, rowvar=False),
                                   np.cov(source, rowvar=False), atol=1e-7)

        full_aligned = runner.align_target_features(source, target, "coral", regularization=0.0)
        np.testing.assert_allclose(full_aligned.mean(axis=0), source.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(np.cov(full_aligned, rowvar=False),
                                   np.cov(source, rowvar=False), atol=1e-7)
        self.assertTrue(np.isfinite(runner.align_target_features(
            source[:, :], target[:, :], "coral", regularization=0.0)).all())

        target_z = runner.align_target_features(source, target, "target_zscore")
        np.testing.assert_allclose(target_z.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(target_z.std(axis=0), 1.0, atol=1e-12)

    def test_comparison_suite_uses_six_modes_same_nested_settings_and_separate_outputs(self):
        from types import SimpleNamespace
        calls = []

        def fake_run(**kwargs):
            calls.append(kwargs)
            values = kwargs["regularization_values"]
            chosen_lambda = float(values[0])
            fold = pd.DataFrame({
                "test_subject": np.arange(1, 16), "accuracy": np.linspace(.2, .8, 15),
                "balanced_accuracy": np.linspace(.2, .8, 15),
                "macro_f1": np.linspace(.2, .8, 15),
            })
            choices = pd.DataFrame({"C": np.full(15, .001),
                                    "coral_lambda": np.full(15, chosen_lambda)})
            return {"fold_metrics": fold, "hyperparameter_choices": choices}

        with patch.object(runner, "run_corrected_nested_loso", side_effect=fake_run), \
             patch.object(Path, "exists", return_value=False), \
             patch.object(Path, "mkdir"), patch.object(pd.DataFrame, "to_csv"):
            summary = runner.run_coral_comparison_suite(
                output_dir=Path("new-coral-suite"), selector_method="stability_aware",
                channel_budget=32, seed=9, inner_splits=3, calibration_splits=3,
            )
        self.assertEqual(len(calls), 6)
        self.assertEqual(summary.experiment.tolist(), [
            "no_adaptation", "target_only_zscoring", "mean_only_alignment",
            "covariance_only_alignment", "full_coral", "full_coral_lambda_sweep",
        ])
        self.assertEqual([c["output_dir"].name for c in calls], summary.experiment.tolist())
        self.assertEqual({c["selector_method"] for c in calls}, {"stability_aware"})
        self.assertEqual({c["channel_budget"] for c in calls}, {32})
        self.assertEqual({c["seed"] for c in calls}, {9})
        self.assertEqual(calls[-1]["regularization_values"], runner.CORAL_LAMBDA_SWEEP)
        self.assertEqual(calls[-2]["regularization_values"], (1.0,))

    def test_lambda_zero_is_allowed_but_negative_lambda_is_rejected(self):
        params = {"C": .001, "coral_lambda": 0.0}
        Xs = np.random.default_rng(7).normal(size=(40, 8))
        Xt = np.random.default_rng(8).normal(size=(35, 8))
        y = np.tile(np.arange(4), 10)
        scores = runner.coral_decision_scores(Xs, y, Xt, params, adaptation_mode="coral")
        self.assertTrue(np.isfinite(scores).all())
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            runner._run_corrected_nested_loso_once(
                "unused", Path("unused"), 2, 2, 1, "all_62", None, 62,
                "all_62", 0, (.5,), True, "T->S", "tikhonov", (-.1,), "coral",
                dataset=self.dataset,
            )

    def test_outer_training_class_order_requires_every_seed_iv_class(self):
        self.assertEqual(runner.outer_training_class_order(np.tile(np.arange(4), 3)),
                         runner.SEED_IV_CLASS_LABELS)
        with self.assertRaisesRegex(ValueError, "must contain all classes"):
            runner.outer_training_class_order(np.tile(np.arange(3), 4))


if __name__ == "__main__":
    unittest.main()
