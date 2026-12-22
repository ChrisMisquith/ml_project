"""Corrected nested LOSO evaluation runner for stability-selected EEG + CORAL.

This runner preserves the existing joint LinearSVC/CORAL grid from Experiment F,
but nests channel selection, scaling and model selection by subject. Outputs are
written only beneath outputs/corrected_nested_loso/.
"""

from pathlib import Path
import hashlib
import json
import argparse
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.svm import LinearSVC

from src.calibration import GroupSafeTemperatureScalingCalibrator
from src.channel_features import physical_channel_feature_indices
from src.channel_selection import select_stability_aware_channels
from src.channel_selection import (
    select_random_channels, select_predictive_importance_channels,
    select_variance_channels, select_anova_channels,
)
from src.data_loader import load_seed_iv_dataset
from src.nested_loso import (
    cross_fit_calibration,
    nested_parameter_search,
    select_channels_for_partition,
    training_uncertainty_thresholds,
)
from src.selective_prediction import compute_max_probability_uncertainty
from src.subject_split import get_loso_splits

OUTPUT_DIR = Path("outputs/corrected_nested_loso")
PARAMETER_GRID = tuple(
    {"C": c_value, "coral_lambda": reg}
    for c_value in (0.0005, 0.001, 0.005, 0.01)
    for reg in (0.25, 0.5, 1.0, 2.0)
)
EXPECTED_OUTPUTS = (
    "nested_loso_predictions.csv", "nested_loso_fold_metrics.csv",
    "nested_loso_subject_metrics.csv", "nested_loso_hyperparameter_choices.csv",
    "nested_loso_channel_selections.csv", "nested_loso_calibration_metrics.csv",
    "nested_loso_calibration_predictions.csv",
    "nested_loso_report.md",
)
CORAL_LAMBDA_SWEEP = (0.0, 0.01, 0.1, 1.0, 10.0)
COMPARISON_OUTPUTS = ("coral_comparison_summary.csv",)
# Fixed SEED-IV label encoding used by the dataset and calibration code:
# 0=neutral, 1=sad, 2=fear, 3=happy. Independent of any held-out fold.
SEED_IV_CLASS_LABELS = (0, 1, 2, 3)


def assert_output_paths_available(output_dir: Path) -> None:
    """Prevent a corrected run from replacing any prior result artifacts."""
    output_dir = Path(output_dir)
    existing = [name for name in EXPECTED_OUTPUTS if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite corrected LOSO artifacts in {output_dir}: {existing}")


def stability_selector(X: np.ndarray, y: np.ndarray, metadata: pd.DataFrame,
                       *, seed: int, budget: int = 32) -> List[int]:
    return select_stability_aware_channels(
        X, y, metadata, budget=budget, n_splits=3, seed=seed,
        method="multiplicative",
    )[0]


def _derive_split_seed(global_seed: int, fold: int, stage: str, budget: int,
                       replicate: int, training_subjects: Sequence[Any]) -> int:
    payload = [int(global_seed), int(fold), str(stage), int(budget), int(replicate),
               sorted(map(str, training_subjects))]
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def _make_fold_selector(method: str, budget: int, global_seed: int, fold: int,
                        replicate: int = 0, stage: str = "outer",
                        callback: Optional[Callable] = None):
    """Normalize all supported selector APIs to a seeded physical-index list."""
    if not 1 <= int(budget) <= 62:
        raise ValueError("channel_budget must be between 1 and 62")
    supported = {"all_62", "random", "predictive_importance", "stability_aware", "variance", "anova", "custom"}
    if method not in supported:
        raise ValueError(f"Unsupported selector method {method!r}; expected one of {sorted(supported)}")
    if method == "all_62" and budget != 62:
        raise ValueError("all_62 selection requires channel_budget=62")
    if method == "custom" and callback is None:
        raise ValueError("custom selector method requires channel_selector callback")

    def checked(X, y, metadata):
        split_seed = _derive_split_seed(
            global_seed, fold, stage, budget, replicate, metadata.subject_id.unique()
        )
        if method == "all_62":
            raw_result = list(range(62))
        elif method == "random":
            raw_result = select_random_channels(budget, seed=split_seed)
        elif method == "predictive_importance":
            raw_result = select_predictive_importance_channels(
                X, y, metadata, budget=budget, n_splits=3, seed=split_seed
            )
        elif method == "stability_aware":
            raw_result = select_stability_aware_channels(
                X, y, metadata, budget=budget, n_splits=3, seed=split_seed,
                method="multiplicative",
            )
        elif method == "variance":
            raw_result = select_variance_channels(X, budget=budget)
        elif method == "anova":
            raw_result = select_anova_channels(X, y, budget=budget)
        else:
            raw_result = callback(X, y, metadata)
        # Mistake 2 supervised selectors return (channels, diagnostics); random/all
        # return channels directly. Normalize both without losing physical indices.
        candidate = raw_result[0] if isinstance(raw_result, tuple) else raw_result
        channels = list(map(int, candidate))
        if len(channels) != budget or len(set(channels)) != budget:
            raise ValueError(f"Channel selector must return exactly {budget} unique physical channels")
        if any(ch < 0 or ch >= 62 for ch in channels):
            raise ValueError("Channel selector returned an invalid physical channel index")
        checked.last_seed = split_seed
        checked.last_channels = channels
        return channels
    checked.method = method
    checked.last_seed = None
    return checked


def _physical_feature_builder(channels):
    return physical_channel_feature_indices(channels, input_feature_count=310,
                                            num_bands=5, total_channels=62)


def validate_seed_iv_inputs(X: np.ndarray, metadata: pd.DataFrame) -> None:
    """Enforce the declared SEED-IV 15-subject, 62-by-5 input protocol."""
    unique_subjects = metadata.subject_id.nunique()
    if unique_subjects != 15:
        raise ValueError(f"SEED-IV nested LOSO expects exactly 15 subjects; found {unique_subjects}")
    if X.ndim != 2 or X.shape[1] != 310:
        raise ValueError(f"SEED-IV nested LOSO expects 310 channel-band features; got {X.shape}")
    if "session_id" not in metadata.columns or metadata["session_id"].isna().any():
        raise ValueError("SEED-IV nested LOSO requires a nonmissing session_id for every window")


def outer_training_class_order(y_train: np.ndarray) -> tuple:
    """Return the score-column order using only one outer-training partition."""
    class_order = tuple(np.sort(np.unique(np.asarray(y_train))).tolist())
    if class_order != SEED_IV_CLASS_LABELS:
        raise ValueError(
            "SEED-IV outer-training subjects must contain all classes "
            f"{SEED_IV_CLASS_LABELS}; found {class_order}"
        )
    return class_order


def _symmetric_matrix_power(matrix: np.ndarray, power: float,
                            eigenvalue_floor: float = 1e-8) -> np.ndarray:
    """Symmetric matrix power with an explicit numerical floor (not ridge lambda)."""
    symmetric = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(symmetric)
    return (vectors * np.maximum(values, eigenvalue_floor) ** power) @ vectors.T


def align_target_features(X_source: np.ndarray, X_target: np.ndarray, mode: str,
                          regularization: float = 1.0) -> np.ndarray:
    """Apply a target-feature-only alignment after source-fitted scaling.

    CORAL uses T->S: A = (Ct + lambda I)^(-1/2)(Cs + lambda I)^(1/2).
    For lambda=0 the covariance remains unregularized; an eigenvalue floor of
    1e-8 is used only while computing matrix powers to prevent numerical failure.
    """
    supported = {"none", "target_zscore", "mean_only", "covariance_only", "coral"}
    if mode not in supported:
        raise ValueError(f"Unsupported alignment mode {mode!r}; expected one of {sorted(supported)}")
    if mode == "none":
        return np.array(X_target, copy=True)
    mu_s = np.mean(X_source, axis=0)
    mu_t = np.mean(X_target, axis=0)
    if mode == "target_zscore":
        std_t = np.std(X_target, axis=0)
        return (X_target - mu_t) / np.maximum(std_t, 1e-8)
    if mode == "mean_only":
        return X_target - mu_t + mu_s
    if regularization < 0:
        raise ValueError("CORAL regularization must be nonnegative")
    d = X_source.shape[1]
    identity = np.eye(d)
    cov_s = np.atleast_2d(np.cov(X_source - mu_s, rowvar=False)) + regularization * identity
    cov_t = np.atleast_2d(np.cov(X_target - mu_t, rowvar=False)) + regularization * identity
    invsqrt_t = _symmetric_matrix_power(cov_t, -0.5)
    sqrt_s = _symmetric_matrix_power(cov_s, 0.5)
    transform = invsqrt_t @ sqrt_s
    transformed = (X_target - mu_t) @ transform
    if mode == "covariance_only":
        return transformed + mu_t
    return transformed + mu_s


def coral_decision_scores(X_train: np.ndarray, y_train: np.ndarray,
                          X_target: np.ndarray, params: Mapping[str, Any],
                          *, seed: int = 42, direction: str = "T->S",
                          covariance_estimator: str = "tikhonov",
                          adaptation_mode: str = "coral",
                          alignment_scope: str = "pooled",
                          target_session_ids: Optional[Sequence[Any]] = None) -> np.ndarray:
    """Source-scaled target-feature-only CORAL/inductive decision scores."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.covariance import OAS, LedoitWolf

    if direction not in {"T->S", "S->T"}:
        raise ValueError("direction must be 'T->S' or 'S->T'")
    if covariance_estimator not in {"tikhonov", "oas", "ledoit_wolf"}:
        raise ValueError("covariance_estimator must be tikhonov, oas, or ledoit_wolf")
    if adaptation_mode not in {"coral", "none", "target_zscore", "mean_only", "covariance_only"}:
        raise ValueError("Supported adaptation_mode values: coral, none, target_zscore, mean_only, covariance_only")
    if adaptation_mode in {"target_zscore", "mean_only", "covariance_only"} and direction != "T->S":
        raise ValueError(f"{adaptation_mode} is defined only for the T->S comparison")
    if alignment_scope not in {"pooled", "sessionwise"}:
        raise ValueError("alignment_scope must be 'pooled' or 'sessionwise'")
    if alignment_scope == "sessionwise":
        if adaptation_mode != "coral" or direction != "T->S":
            raise ValueError("Session-wise scope supports full CORAL in the T->S direction only")
        if target_session_ids is None or len(target_session_ids) != len(X_target):
            raise ValueError("Session-wise CORAL requires one target_session_id per target row")
        session_ids = np.asarray(target_session_ids)
        if pd.isna(session_ids).any():
            raise ValueError("Session-wise CORAL target session IDs cannot be missing")
        scores = None
        for session_id in pd.unique(session_ids):
            session_rows = np.flatnonzero(session_ids == session_id)
            session_scores = coral_decision_scores(
                X_train, y_train, X_target[session_rows], params, seed=seed,
                direction=direction, covariance_estimator=covariance_estimator,
                adaptation_mode=adaptation_mode, alignment_scope="pooled",
            )
            if scores is None:
                scores = np.empty((len(X_target), session_scores.shape[1]), dtype=float)
            scores[session_rows] = session_scores
        return scores

    scaler = StandardScaler().fit(X_train)
    Xs = scaler.transform(X_train)
    Xt = scaler.transform(X_target)
    clf = LinearSVC(dual=False, C=float(params["C"]), random_state=seed,
                    max_iter=2000, tol=1e-2)

    def fit_classifier(X_fit: np.ndarray) -> None:
        clf.fit(X_fit, y_train)
        fitted_order = tuple(np.asarray(clf.classes_).tolist())
        if fitted_order != SEED_IV_CLASS_LABELS:
            raise ValueError(
                "Classifier score columns do not match the fixed SEED-IV class order "
                f"{SEED_IV_CLASS_LABELS}; found {fitted_order}"
            )

    if adaptation_mode == "none":
        fit_classifier(Xs)
        return clf.decision_function(Xt)
    if adaptation_mode in {"target_zscore", "mean_only"}:
        Xt_aligned = align_target_features(Xs, Xt, adaptation_mode)
        fit_classifier(Xs)
        return clf.decision_function(Xt_aligned)
    if covariance_estimator == "tikhonov":
        regularization = float(params["coral_lambda"])
    else:
        estimator_type = OAS if covariance_estimator == "oas" else LedoitWolf
        est_s, est_t = estimator_type().fit(Xs), estimator_type().fit(Xt)
        # Preserve the existing estimator convention by using its covariance
        # estimates; the shared helper below uses empirical covariances for Tikhonov.
        mu_s, mu_t = est_s.location_, est_t.location_
        cov_s, cov_t = est_s.covariance_, est_t.covariance_
        lam = 0.0
        d = Xs.shape[1]
        invsqrt_t = _symmetric_matrix_power(cov_t, -0.5)
        sqrt_s = _symmetric_matrix_power(cov_s, 0.5)
        aligned_centered = (Xt - mu_t) @ (invsqrt_t @ sqrt_s)
        Xt_aligned = aligned_centered + (mu_t if adaptation_mode == "covariance_only" else mu_s)
        if direction == "S->T":
            invsqrt_s = _symmetric_matrix_power(cov_s, -0.5)
            sqrt_t = _symmetric_matrix_power(cov_t, 0.5)
            Xs_aligned = (Xs - mu_s) @ (invsqrt_s @ sqrt_t) + mu_t
            fit_classifier(Xs_aligned)
            return clf.decision_function(Xt)
        fit_classifier(Xs)
        return clf.decision_function(Xt_aligned)
    Xt_aligned = align_target_features(Xs, Xt, adaptation_mode, regularization)
    if direction == "T->S":
        fit_classifier(Xs)
        return clf.decision_function(Xt_aligned)
    mu_s, mu_t = Xs.mean(axis=0), Xt.mean(axis=0)
    d = Xs.shape[1]
    cov_s = np.atleast_2d(np.cov(Xs - mu_s, rowvar=False)) + regularization * np.eye(d)
    cov_t = np.atleast_2d(np.cov(Xt - mu_t, rowvar=False)) + regularization * np.eye(d)
    invsqrt_s = _symmetric_matrix_power(cov_s, -0.5)
    sqrt_t = _symmetric_matrix_power(cov_t, 0.5)
    Xs_aligned = (Xs - mu_s) @ (invsqrt_s @ sqrt_t) + mu_t
    fit_classifier(Xs_aligned)
    return clf.decision_function(Xt)


def _selector_for(seed: int):
    return lambda Xs, ys, meta: stability_selector(Xs, ys, meta, seed=seed)


def _run_corrected_nested_loso_once(config_path: str, output_dir: Path,
                                    inner_splits: int, calibration_splits: int,
                                    seed: int, selector_method: str,
                                    channel_selector: Optional[Callable], channel_budget: int,
                                    channel_selection_name: Optional[str], random_replicate: int,
                                    coverage_thresholds: Sequence[float],
                                    preserve_prediction_details: bool,
                                    coral_direction: str, covariance_estimator: str,
                                    regularization_values: Sequence[float], adaptation_mode: str,
                                    alignment_scope: str = "pooled",
                                    dataset=None) -> Dict[str, pd.DataFrame]:
    """Run nested LOSO, calibration and threshold derivation on the full dataset."""
    output_dir = Path(output_dir)
    assert_output_paths_available(output_dir)
    dataset = dataset or load_seed_iv_dataset(config_path=config_path)
    X, y, metadata = dataset.X, dataset.y, dataset.metadata
    validate_seed_iv_inputs(X, metadata)
    selector_name = channel_selection_name or (
        selector_method if channel_selector is None
        else getattr(channel_selector, "__name__", "custom_selector")
    )
    if adaptation_mode not in {"coral", "none", "target_zscore", "mean_only", "covariance_only"}:
        raise ValueError("Supported adaptation modes: coral, none, target_zscore, mean_only, covariance_only")
    if covariance_estimator not in {"tikhonov", "oas", "ledoit_wolf"}:
        raise ValueError("Supported covariance estimators: tikhonov, oas, ledoit_wolf")
    if coral_direction not in {"T->S", "S->T"}:
        raise ValueError("coral_direction must be 'T->S' or 'S->T'")
    if adaptation_mode in {"target_zscore", "mean_only", "covariance_only"} and coral_direction != "T->S":
        raise ValueError(f"{adaptation_mode} is defined only for the T->S comparison")
    if alignment_scope not in {"pooled", "sessionwise"}:
        raise ValueError("alignment_scope must be 'pooled' or 'sessionwise'")
    if alignment_scope == "sessionwise" and (adaptation_mode != "coral" or "session_id" not in metadata):
        raise ValueError("Session-wise scope requires full CORAL and metadata.session_id")
    if alignment_scope == "sessionwise" and coral_direction != "T->S":
        raise ValueError("Session-wise scope supports only the T->S alignment direction")
    if selector_method == "random" and random_replicate < 1:
        raise ValueError("Random selector runs require a positive replicate index")
    if adaptation_mode in {"coral", "covariance_only"} and covariance_estimator == "tikhonov":
        effective_regularization = tuple(map(float, regularization_values))
        if not effective_regularization or any(value < 0 for value in effective_regularization):
            raise ValueError("Tikhonov regularization_values must be nonempty and nonnegative")
    else:
        effective_regularization = (0.0,)
    parameter_grid = tuple(
        {"C": c_value, "coral_lambda": reg}
        for c_value in (0.0005, 0.001, 0.005, 0.01)
        for reg in effective_regularization
    )
    fold_rows, prediction_rows, parameter_rows, channel_rows, calibration_rows = [], [], [], [], []
    calibration_prediction_rows = []
    subject_rows = []

    for fold, test_subject, train_idx, test_idx in get_loso_splits(metadata, "subject_id"):
        Xtr, ytr = X[train_idx], y[train_idx]
        Xte, yte = X[test_idx], y[test_idx]
        class_order = outer_training_class_order(ytr)
        mtr = metadata.iloc[train_idx].reset_index(drop=True)
        train_subjects = set(mtr.subject_id.unique())
        assert test_subject not in train_subjects
        selector = _make_fold_selector(
            "custom" if channel_selector is not None else selector_method,
            channel_budget, seed, fold, random_replicate, "outer", channel_selector,
        )

        def predict_labels(x_fit, y_fit, x_val, params):
            return np.argmax(coral_decision_scores(
                x_fit, y_fit, x_val, params, seed=seed + fold,
                direction=coral_direction, covariance_estimator=covariance_estimator,
                adaptation_mode=adaptation_mode, alignment_scope=alignment_scope,
            ), axis=1)

        def predict_labels_with_metadata(x_fit, y_fit, x_val, params, validation_metadata):
            return np.argmax(coral_decision_scores(
                x_fit, y_fit, x_val, params, seed=seed + fold,
                direction=coral_direction, covariance_estimator=covariance_estimator,
                adaptation_mode=adaptation_mode, alignment_scope=alignment_scope,
                target_session_ids=(validation_metadata.session_id.to_numpy()
                                    if alignment_scope == "sessionwise" else None),
            ), axis=1)

        best_params, inner_audit = nested_parameter_search(
            Xtr, ytr, mtr, parameter_grid, selector, predict_labels,
            score=accuracy_score, n_splits=inner_splits,
            feature_builder=_physical_feature_builder,
            fit_predict_with_validation_metadata=(
                predict_labels_with_metadata if alignment_scope == "sessionwise" else None
            ),
        )
        outer_channels = select_channels_for_partition(
            Xtr, ytr, mtr, selector, forbidden_subjects={test_subject}
        )
        outer_selection_seed = selector.last_seed
        outer_features = _physical_feature_builder(outer_channels)
        if len(outer_features) != 5 * channel_budget:
            raise AssertionError("Outer selected channels did not expand to five features each")

        # Nested source-only calibration OOF scores. Each scored subject is excluded
        # from channel selection, hyperparameter selection, scaling and classifier fit.
        calibration_scores = np.zeros((len(ytr), len(class_order)), dtype=float)
        calibration_groups = mtr.subject_id.to_numpy()
        calibration_selector_audit = []
        from src.nested_loso import grouped_splits
        for cal_split, (cal_train, cal_val) in enumerate(
                grouped_splits(calibration_groups, calibration_splits), start=1):
            cal_meta = mtr.iloc[cal_train].reset_index(drop=True)
            cal_selector = _make_fold_selector(
                "custom" if channel_selector is not None else selector_method,
                channel_budget, seed, fold, random_replicate,
                f"calibration_{cal_split}", channel_selector,
            )
            cal_params, _ = nested_parameter_search(
                Xtr[cal_train], ytr[cal_train], cal_meta, parameter_grid,
                cal_selector,
                lambda xa, ya, xb, p: np.argmax(
                    coral_decision_scores(
                        xa, ya, xb, p, seed=seed + fold * 100 + cal_split,
                        direction=coral_direction, covariance_estimator=covariance_estimator,
                        adaptation_mode=adaptation_mode,
                    ), axis=1
                ),
                score=accuracy_score, n_splits=inner_splits,
                feature_builder=_physical_feature_builder,
                fit_predict_with_validation_metadata=(
                    lambda xa, ya, xb, p, validation_metadata: np.argmax(
                        coral_decision_scores(
                            xa, ya, xb, p, seed=seed + fold * 100 + cal_split,
                            direction=coral_direction,
                            covariance_estimator=covariance_estimator,
                            adaptation_mode=adaptation_mode,
                            alignment_scope=alignment_scope,
                            target_session_ids=(validation_metadata.session_id.to_numpy()
                                                if alignment_scope == "sessionwise" else None),
                        ), axis=1
                    )
                ) if alignment_scope == "sessionwise" else None,
            )
            cal_channels = select_channels_for_partition(
                Xtr[cal_train], ytr[cal_train], cal_meta, cal_selector,
                forbidden_subjects=set(calibration_groups[cal_val]),
            )
            calibration_selector_audit.append({
                "calibration_split": cal_split,
                "fit_subjects": sorted(map(int, cal_meta.subject_id.unique())),
                "scored_subjects": sorted(map(int, np.unique(calibration_groups[cal_val]))),
                "selected_channels": cal_channels,
                "selection_seed": cal_selector.last_seed,
            })
            cal_features = _physical_feature_builder(cal_channels)
            if len(cal_features) != 5 * channel_budget:
                raise AssertionError("Calibration channels did not expand to five features each")
            calibration_scores[cal_val] = coral_decision_scores(
                Xtr[cal_train][:, cal_features], ytr[cal_train],
                Xtr[cal_val][:, cal_features], cal_params,
                seed=seed + fold * 100 + cal_split,
                direction=coral_direction, covariance_estimator=covariance_estimator,
                adaptation_mode=adaptation_mode, alignment_scope=alignment_scope,
                target_session_ids=(mtr.iloc[cal_val].session_id.to_numpy()
                                    if alignment_scope == "sessionwise" else None),
            )

        calibrated_oof, cal_audit = cross_fit_calibration(
            calibration_scores, ytr, calibration_groups,
            GroupSafeTemperatureScalingCalibrator, n_splits=calibration_splits,
        )
        thresholds = training_uncertainty_thresholds(calibrated_oof, coverage_thresholds)
        final_calibrator = GroupSafeTemperatureScalingCalibrator().fit(calibration_scores, ytr)

        # Persist source-subject cross-fitted calibration rows for downstream
        # uncertainty analysis. These probabilities are cross-fitted by subject;
        # no outer-test rows enter their generation or threshold estimation.
        raw_calibration_logits = calibration_scores - np.max(
            calibration_scores, axis=1, keepdims=True
        )
        raw_calibration_exp = np.exp(raw_calibration_logits)
        raw_calibration_probs = raw_calibration_exp / raw_calibration_exp.sum(
            axis=1, keepdims=True
        )
        calibration_max_probability = np.max(calibrated_oof, axis=1)
        calibration_entropy = -np.sum(
            calibrated_oof * np.log(np.clip(calibrated_oof, 1e-15, 1.0)), axis=1
        )
        calibration_top_two = np.partition(calibrated_oof, -2, axis=1)[:, -2:]
        calibration_margin = calibration_top_two[:, 1] - calibration_top_two[:, 0]
        for calibration_row, global_row in enumerate(train_idx):
            record = {
                "fold": fold,
                "outer_test_subject": test_subject,
                "calibration_subject": calibration_groups[calibration_row],
                "sample_index": int(global_row),
                "session_id": metadata.iloc[global_row]["session_id"],
                "true_label": int(ytr[calibration_row]),
                "maximum_probability": float(calibration_max_probability[calibration_row]),
                "predictive_entropy": float(calibration_entropy[calibration_row]),
                "margin": float(calibration_margin[calibration_row]),
                "u_max": float(1.0 - calibration_max_probability[calibration_row]),
            }
            for class_index in range(calibration_scores.shape[1]):
                record[f"decision_score_class_{class_index}"] = float(
                    calibration_scores[calibration_row, class_index]
                )
                record[f"raw_probability_class_{class_index}"] = float(
                    raw_calibration_probs[calibration_row, class_index]
                )
                record[f"probability_class_{class_index}"] = float(
                    calibrated_oof[calibration_row, class_index]
                )
            calibration_prediction_rows.append(record)

        scores_test = coral_decision_scores(
            Xtr[:, outer_features], ytr, Xte[:, outer_features], best_params,
            seed=seed + fold, direction=coral_direction,
            covariance_estimator=covariance_estimator, adaptation_mode=adaptation_mode,
            alignment_scope=alignment_scope,
            target_session_ids=(metadata.iloc[test_idx].session_id.to_numpy()
                                if alignment_scope == "sessionwise" else None),
        )
        probs_test = final_calibrator.predict_proba(scores_test)
        pred = np.argmax(scores_test, axis=1)
        uncertainty = compute_max_probability_uncertainty(probs_test)
        max_probability = np.max(probs_test, axis=1)
        entropy = -np.sum(probs_test * np.log(np.clip(probs_test, 1e-15, 1.0)), axis=1)
        metrics = {
            "accuracy": accuracy_score(yte, pred),
            "balanced_accuracy": balanced_accuracy_score(yte, pred),
            "macro_f1": f1_score(yte, pred, average="macro", zero_division=0),
        }
        fold_rows.append({"fold": fold, "test_subject": test_subject, "n_channels": len(outer_channels),
                          "channel_selection_method": selector_name,
                          "channel_budget": channel_budget, "random_replicate": random_replicate,
                          "coral_direction": coral_direction,
                          "covariance_estimator": covariance_estimator,
                          "adaptation_mode": adaptation_mode,
                          "alignment_scope": alignment_scope,
                          **metrics, "calibrated_nll": log_loss(yte, probs_test, labels=np.arange(probs_test.shape[1])),
                          **{f"coverage_{int(cov * 100)}": float(np.mean(uncertainty <= thresholds[cov]))
                             for cov in thresholds},
                          "selected_channels": ",".join(dataset.channels[i] for i in outer_channels),
                          **best_params})
        subject_record = {
            "test_subject": test_subject, "fold": fold,
            "alignment_scope": alignment_scope,
            "channel_selection_method": selector_name, "channel_budget": channel_budget,
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"], "sample_count": int(len(yte)),
            "random_replicate": random_replicate,
        }
        for cov, threshold in thresholds.items():
            accepted = uncertainty <= threshold
            subject_record[f"coverage_{int(cov * 100)}"] = float(np.mean(accepted))
            subject_record[f"selective_accuracy_{int(cov * 100)}"] = (
                float(np.mean(pred[accepted] == yte[accepted])) if np.any(accepted) else np.nan
            )
        subject_rows.append(subject_record)
        parameter_rows.append({"fold": fold, "test_subject": test_subject,
                               "channel_selection_method": selector_name,
                               "alignment_scope": alignment_scope,
                               "channel_budget": channel_budget,
                               "random_replicate": random_replicate, **best_params,
                               "inner_scores": json.dumps(
                                   inner_audit,
                                   default=lambda value: value.item() if isinstance(value, np.generic) else str(value),
                               )})
        channel_rows.append({"fold": fold, "test_subject": test_subject,
                             "channel_selection_method": selector_name,
                             "channel_budget": channel_budget,
                             "selection_seed": outer_selection_seed,
                             "random_replicate": random_replicate,
                             "selected_channels": ",".join(dataset.channels[i] for i in outer_channels),
                             "n_channels": len(outer_channels)})
        calibration_rows.append({"fold": fold, "test_subject": test_subject,
                                 "temperature": float(final_calibrator.temperature_),
                                 "thresholds": repr(thresholds), "crossfit_audit": repr(cal_audit),
                                 "selector_audit": json.dumps(calibration_selector_audit),
                                 "random_replicate": random_replicate,
                                 "calibration_nll": log_loss(ytr, final_calibrator.predict_proba(calibration_scores),
                                                             labels=np.arange(calibration_scores.shape[1]))})
        for i, row_idx in enumerate(test_idx):
            record = {"fold": fold, "test_subject": test_subject,
                      "selector_method": selector_name, "channel_budget": channel_budget,
                      "alignment_scope": alignment_scope,
                      "random_replicate": random_replicate,
                      "sample_index": int(row_idx),
                      "session_id": metadata.iloc[row_idx]["session_id"],
                      "true_label": int(yte[i]),
                      "predicted_label": int(pred[i]), "u_max": float(uncertainty[i]),
                      "maximum_probability": float(max_probability[i]),
                      "predictive_entropy": float(entropy[i])}
            for cov, threshold in thresholds.items():
                record[f"accepted_at_{int(cov * 100)}pct_training_threshold"] = bool(
                    uncertainty[i] <= threshold
                )
            if preserve_prediction_details:
                for cls in range(scores_test.shape[1]):
                    record[f"decision_score_class_{cls}"] = float(scores_test[i, cls])
                    record[f"probability_class_{cls}"] = float(probs_test[i, cls])
            prediction_rows.append(record)
        print(f"Completed nested outer fold {fold}/15 (subject {test_subject})", flush=True)

    frames = {
        "predictions": pd.DataFrame(prediction_rows),
        "fold_metrics": pd.DataFrame(fold_rows),
        "subject_metrics": pd.DataFrame(subject_rows),
        "hyperparameter_choices": pd.DataFrame(parameter_rows),
        "channel_selections": pd.DataFrame(channel_rows),
        "calibration_metrics": pd.DataFrame(calibration_rows),
        "calibration_predictions": pd.DataFrame(calibration_prediction_rows),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    file_names = {
        "predictions": "nested_loso_predictions.csv",
        "fold_metrics": "nested_loso_fold_metrics.csv",
        "subject_metrics": "nested_loso_subject_metrics.csv",
        "hyperparameter_choices": "nested_loso_hyperparameter_choices.csv",
        "channel_selections": "nested_loso_channel_selections.csv",
        "calibration_metrics": "nested_loso_calibration_metrics.csv",
        "calibration_predictions": "nested_loso_calibration_predictions.csv",
    }
    for key, frame in frames.items():
        frame.to_csv(output_dir / file_names[key], index=False)
    summary = frames["fold_metrics"][["accuracy", "balanced_accuracy", "macro_f1"]].agg(["mean", "std"])
    report = f"""# Corrected nested LOSO evaluation

This result uses 15-fold outer LOSO. The configured physical-channel selector is refit
separately in every inner training split. Scaling, classifier
fitting and source covariance estimation use that split's training subjects; CORAL uses
unlabeled validation/outer-test features for target covariance. The outer test labels are
used only for final metrics.

The existing joint grid was retained: LinearSVC C in {{0.0005, 0.001, 0.005, 0.01}} and
{covariance_estimator} covariance with regularization values {effective_regularization}.
Direction is {coral_direction}; adaptation mode is {adaptation_mode}. Supported modes are
T->S/S->T with tikhonov/OAS/Ledoit-Wolf covariance, plus no-adaptation,
target-only z-scoring, mean-only and covariance-only controls. For Tikhonov lambda=0,
the covariance is not ridge-regularized; a 1e-8 eigenvalue floor is used only for
stable matrix powers.
Conditional/class-aware CORAL variants are not implemented here. This is a transductive unlabeled-target
adaptation protocol when adaptation_mode is coral, not an inductive protocol. Temperature scores are generated through
nested subject-held-out selection/tuning; temperature is cross-fitted for threshold
estimation. The final calibrator is then fit on source-only cross-fitted scores.
Those source cross-fitted scores come from models trained on smaller outer-training
subsets with subset-specific channel and hyperparameter selection, while outer-test
scores come from the final model fit using all outer-training subjects and the outer-fold
choices. This can create a calibration score-distribution shift; the calibration
procedure is unchanged and its impact requires separate evaluation.
Alignment scope: {alignment_scope}.

## Outer-fold summary

```text
{summary.to_string()}
```

Physical channel selector: {selector_name}; channel budget: {channel_budget}; replicate: {random_replicate}.
CORAL direction: {coral_direction}; covariance estimator: {covariance_estimator}; adaptation mode: {adaptation_mode}.
Each
selected physical channel contributes all five frequency-band columns. The full
per-fold and per-subject values are recorded in the adjacent CSV files.
"""
    (output_dir / "nested_loso_report.md").write_text(report, encoding="utf-8")
    return frames


def run_corrected_nested_loso(config_path: str = "config.yaml",
                              output_dir: Path = OUTPUT_DIR,
                              inner_splits: int = 3,
                              calibration_splits: int = 3,
                              seed: int = 42,
                              selector_method: str = "stability_aware",
                              channel_budget: int = 32,
                              random_replicates: int = 10,
                              channel_selector: Optional[Callable] = None,
                              channel_selection_name: Optional[str] = None,
                              coverage_thresholds: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 1.0),
                              preserve_prediction_details: bool = True,
                              coral_direction: str = "T->S",
                              covariance_estimator: str = "tikhonov",
                              regularization_values: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
                              adaptation_mode: str = "coral",
                              alignment_scope: str = "pooled") -> Dict[str, pd.DataFrame]:
    """Run one nested protocol; random mode writes independently seeded replicates.

    Built-in selector methods: all_62, random, predictive_importance,
    stability_aware, variance and anova. Alignment modes: coral, none,
    target_zscore, mean_only and covariance_only.
    """
    output_dir = Path(output_dir)
    assert_output_paths_available(output_dir)
    if channel_selector is None and selector_method not in {
        "all_62", "random", "predictive_importance", "stability_aware", "variance", "anova"
    }:
        raise ValueError(f"Unknown selector_method: {selector_method}")
    if channel_selector is not None:
        selector_method = "custom"
    if selector_method == "random" and random_replicates < 10:
        raise ValueError("Random selection requires at least 10 independent replicates")
    dataset = load_seed_iv_dataset(config_path=config_path)
    validate_seed_iv_inputs(dataset.X, dataset.metadata)

    replicate_ids = range(1, random_replicates + 1) if selector_method == "random" else (0,)
    results = []
    for replicate in replicate_ids:
        child_dir = (output_dir / f"random_replicate_{replicate:02d}"
                     if selector_method == "random" else output_dir)
        results.append(_run_corrected_nested_loso_once(
            config_path, child_dir, inner_splits, calibration_splits, seed,
            selector_method, channel_selector, channel_budget, channel_selection_name,
            replicate, coverage_thresholds, preserve_prediction_details,
            coral_direction, covariance_estimator, regularization_values,
            adaptation_mode, alignment_scope, dataset=dataset,
        ))

    if len(results) == 1:
        return results[0]
    frames = {key: pd.concat([result[key] for result in results], ignore_index=True)
              for key in results[0]}
    output_dir.mkdir(parents=True, exist_ok=True)
    file_names = {
        "predictions": "nested_loso_predictions.csv",
        "fold_metrics": "nested_loso_fold_metrics.csv",
        "subject_metrics": "nested_loso_subject_metrics.csv",
        "hyperparameter_choices": "nested_loso_hyperparameter_choices.csv",
        "channel_selections": "nested_loso_channel_selections.csv",
        "calibration_metrics": "nested_loso_calibration_metrics.csv",
        "calibration_predictions": "nested_loso_calibration_predictions.csv",
    }
    for key, frame in frames.items():
        frame.to_csv(output_dir / file_names[key], index=False)
    report = ("# Corrected nested LOSO random-channel replicates\n\n"
              f"Random channel budget: {channel_budget}; independent replicates: {random_replicates}; "
              f"global seed: {seed}. Per-split derived seeds and selected channels are recorded "
              "in the hyperparameter and channel-selection CSV files.\n")
    (output_dir / "nested_loso_report.md").write_text(report, encoding="utf-8")
    return frames


def run_coral_comparison_suite(config_path: str = "config.yaml",
                               output_dir: Path = Path("outputs/correction2_coral_comparison"),
                               inner_splits: int = 3,
                               calibration_splits: int = 3,
                               seed: int = 42,
                               selector_method: str = "stability_aware",
                               channel_budget: int = 32,
                               random_replicates: int = 10) -> pd.DataFrame:
    """Run the six requested alignment comparisons through the corrected runner.

    Full CORAL uses the predeclared lambda=1.0 condition; the separate sweep
    selects C and lambda from the exact requested candidate set in inner validation.
    Every experiment gets a new subdirectory and all destinations are preflighted
    before any dataset work starts.
    """
    output_dir = Path(output_dir)
    experiment_configurations = (
        ("no_adaptation", "none", (0.0,)),
        ("target_only_zscoring", "target_zscore", (0.0,)),
        ("mean_only_alignment", "mean_only", (0.0,)),
        ("covariance_only_alignment", "covariance_only", (1.0,)),
        ("full_coral", "coral", (1.0,)),
        ("full_coral_lambda_sweep", "coral", CORAL_LAMBDA_SWEEP),
    )
    if (output_dir / "coral_comparison_summary.csv").exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir / 'coral_comparison_summary.csv'}")
    for name, _, _ in experiment_configurations:
        method_dir = output_dir / name
        assert_output_paths_available(method_dir)
        if selector_method == "random":
            for replicate in range(1, random_replicates + 1):
                assert_output_paths_available(method_dir / f"random_replicate_{replicate:02d}")
    summary_rows = []
    for name, mode, regularization_values in experiment_configurations:
        frames = run_corrected_nested_loso(
            config_path=config_path,
            output_dir=output_dir / name,
            inner_splits=inner_splits,
            calibration_splits=calibration_splits,
            seed=seed,
            selector_method=selector_method,
            channel_budget=channel_budget,
            random_replicates=random_replicates,
            channel_selection_name=selector_method,
            coral_direction="T->S",
            covariance_estimator="tikhonov",
            regularization_values=regularization_values,
            adaptation_mode=mode,
            alignment_scope="pooled",
        )
        fold_metrics = frames["fold_metrics"]
        parameter_choices = frames["hyperparameter_choices"]
        summary_rows.append({
            "experiment": name,
            "adaptation_mode": mode,
            "channel_selection_method": selector_method,
            "channel_budget": channel_budget,
            "outer_subjects": int(fold_metrics.test_subject.nunique()),
            **{f"{metric}_mean": float(fold_metrics[metric].mean())
               for metric in ("accuracy", "balanced_accuracy", "macro_f1")},
            **{f"{metric}_std": float(fold_metrics[metric].std(ddof=1))
               for metric in ("accuracy", "balanced_accuracy", "macro_f1")},
            "selected_C_values": ",".join(map(str, sorted(parameter_choices.C.unique()))),
            "selected_lambda_values": ",".join(
                map(str, sorted(parameter_choices.coral_lambda.unique()))
            ),
        })
    summary = pd.DataFrame(summary_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "coral_comparison_summary.csv", index=False)
    return summary


def run_session_scope_sensitivity(config_path: str = "config.yaml",
                                  output_dir: Path = Path("outputs/correction2_session_sensitivity"),
                                  inner_splits: int = 3,
                                  calibration_splits: int = 3,
                                  seed: int = 42,
                                  selector_method: str = "stability_aware",
                                  channel_budget: int = 32,
                                  random_replicates: int = 10) -> pd.DataFrame:
    """Separately compare pooled and per-session full CORAL; primary suite is unchanged."""
    output_dir = Path(output_dir)
    summary_path = output_dir / "session_scope_comparison_summary.csv"
    report_path = output_dir / "session_scope_sensitivity_report.md"
    existing = [path.name for path in (summary_path, report_path) if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite session sensitivity outputs: {existing}")
    for scope in ("pooled", "sessionwise"):
        assert_output_paths_available(output_dir / scope)
    rows = []
    for scope in ("pooled", "sessionwise"):
        frames = run_corrected_nested_loso(
            config_path=config_path, output_dir=output_dir / scope,
            inner_splits=inner_splits, calibration_splits=calibration_splits,
            seed=seed, selector_method=selector_method, channel_budget=channel_budget,
            random_replicates=random_replicates, channel_selection_name=selector_method,
            coral_direction="T->S", covariance_estimator="tikhonov",
            regularization_values=CORAL_LAMBDA_SWEEP,
            adaptation_mode="coral", alignment_scope=scope,
        )
        subjects = frames["subject_metrics"]
        rows.append({
            "alignment_scope": scope,
            "channel_selection_method": selector_method,
            "channel_budget": channel_budget,
            "outer_subjects": int(subjects.test_subject.nunique()),
            **{f"{metric}_mean": float(subjects[metric].mean()) for metric in METRICS},
            **{f"{metric}_std": float(subjects[metric].std(ddof=1)) for metric in METRICS},
        })
    summary = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    (output_dir / "session_scope_sensitivity_report.md").write_text(
        "# Separate pooled versus session-wise CORAL sensitivity\n\n"
        "This is an additional sensitivity analysis, separate from the primary six-condition comparison. "
        "Both conditions use the same subject-held-out LOSO structure, selector, channel budget, "
        "classifier grid, lambda candidates and unlabeled target features. Pooled CORAL computes "
        "one target covariance from all held-out subject windows across sessions. Session-wise "
        "CORAL computes a target covariance independently for each target session and aligns each "
        "session to the pooled source covariance. No target labels enter either transform. The "
        "nested channel selection, hyperparameter selection and calibration path is rerun separately "
        "for each scope.\n\n"
        + summary.to_string(index=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the six corrected nested LOSO CORAL comparisons")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default="outputs/correction2_coral_comparison")
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--calibration-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selector", default="stability_aware")
    parser.add_argument("--channel-budget", type=int, default=32)
    parser.add_argument("--random-replicates", type=int, default=10)
    parser.add_argument("--session-sensitivity", action="store_true",
                        help="Run a separate pooled-versus-session-wise CORAL sensitivity")
    args = parser.parse_args()
    runner = run_session_scope_sensitivity if args.session_sensitivity else run_coral_comparison_suite
    runner(
        config_path=args.config, output_dir=Path(args.output_dir),
        inner_splits=args.inner_splits, calibration_splits=args.calibration_splits,
        seed=args.seed, selector_method=args.selector,
        channel_budget=args.channel_budget, random_replicates=args.random_replicates,
    )


if __name__ == "__main__":
    main()
