"""Reusable subject-grouped nested LOSO primitives.

Callbacks receive only the rows belonging to the current fit partition. This module
keeps channel selection inside each inner training split and makes the subject sets
available for audit records. Estimators supplied by callers must fit preprocessing
inside their ``fit`` method (normally a sklearn Pipeline).
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
def _feature_indices(channels, X, feature_builder=None, representation=None):
    if feature_builder is None:
        if representation != "channel_level":
            raise ValueError(
                "feature_builder is required unless representation='channel_level' "
                "is explicitly declared"
            )
        indices = np.asarray(channels, dtype=int)
        if np.any(indices < 0) or np.any(indices >= X.shape[1]):
            raise ValueError("Channel-level indices are out of range")
        return indices
    indices = np.asarray(feature_builder(channels), dtype=int)
    if indices.ndim != 1 or len(indices) == 0 or len(set(indices.tolist())) != len(indices):
        raise ValueError("feature_builder must return nonempty unique feature indices")
    if np.any(indices < 0) or np.any(indices >= X.shape[1]):
        raise ValueError("feature_builder returned out-of-range feature indices")
    return indices


@dataclass
class NestedFoldResult:
    fold: int
    test_subject: Any
    selected_channels: List[int]
    best_params: Dict[str, Any]
    y_true: np.ndarray
    y_pred: np.ndarray
    inner_scores: List[Dict[str, Any]]


def grouped_splits(groups: Sequence[Any], n_splits: int):
    """Yield validated row-index splits with no subject overlap."""
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("At least two unique subjects are required for grouped validation")
    actual = min(int(n_splits), n_groups)
    if actual < 2:
        raise ValueError("n_splits must be at least 2")
    splitter = GroupKFold(n_splits=actual)
    dummy = np.zeros(len(groups))
    for tr, va in splitter.split(dummy, groups=groups):
        tr_groups, va_groups = set(groups[tr]), set(groups[va])
        if not tr_groups.isdisjoint(va_groups):
            raise AssertionError("Grouped split contains subject overlap")
        yield tr, va


def select_channels_for_partition(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    selector: Callable[[np.ndarray, np.ndarray, pd.DataFrame], Sequence[int]],
    *,
    subject_key: str = "subject_id",
    forbidden_subjects: Iterable[Any] = (),
) -> List[int]:
    """Select and validate physical indices using exactly the supplied partition."""
    seen = set(metadata[subject_key].unique())
    forbidden = set(forbidden_subjects)
    if not seen.isdisjoint(forbidden):
        raise AssertionError(f"Forbidden subjects reached channel selector: {seen & forbidden}")
    if len(X) != len(y) or len(X) != len(metadata):
        raise ValueError("X, y and metadata must have matching row counts")
    selected = list(map(int, selector(X, y, metadata.reset_index(drop=True))))
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Channel selector must return nonempty unique physical indices")
    return selected


def nested_parameter_search(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    parameter_grid: Sequence[Mapping[str, Any]],
    selector: Callable[[np.ndarray, np.ndarray, pd.DataFrame], Sequence[int]],
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray, Mapping[str, Any]], np.ndarray],
    *,
    score: Callable[[np.ndarray, np.ndarray], float],
    n_splits: int = 3,
    subject_key: str = "subject_id",
    feature_builder: Callable[[Sequence[int]], Sequence[int]] = None,
    representation: str = None,
    fit_predict_with_validation_metadata: Callable = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Choose parameters with channel selection refit in each grouped inner train.

    ``fit_predict`` receives sliced inner train/validation features and is responsible
    for fitting any scaler and estimator exclusively on the inner training rows.
    """
    if not parameter_grid:
        raise ValueError("parameter_grid cannot be empty")
    groups = metadata[subject_key].to_numpy()
    records: List[Dict[str, Any]] = []
    totals = [0.0] * len(parameter_grid)
    counts = [0] * len(parameter_grid)
    for split_id, (tr, va) in enumerate(grouped_splits(groups, n_splits), start=1):
        meta_tr = metadata.iloc[tr].reset_index(drop=True)
        ch = select_channels_for_partition(
            X[tr], y[tr], meta_tr, selector, subject_key=subject_key,
            forbidden_subjects=set(groups[va]),
        )
        feat_idx = _feature_indices(ch, X, feature_builder, representation)
        xtr, xva = X[tr][:, feat_idx], X[va][:, feat_idx]
        for param_i, params in enumerate(parameter_grid):
            if fit_predict_with_validation_metadata is None:
                prediction = fit_predict(xtr, y[tr], xva, params)
            else:
                prediction = fit_predict_with_validation_metadata(
                    xtr, y[tr], xva, params,
                    metadata.iloc[va].reset_index(drop=True),
                )
            pred = np.asarray(prediction)
            value = float(score(y[va], pred))
            totals[param_i] += value
            counts[param_i] += 1
            records.append({"split": split_id, "train_subjects": sorted(set(groups[tr])),
                            "validation_subjects": sorted(set(groups[va])),
                            "selected_channels": ch, "feature_indices": feat_idx.tolist(),
                            "selector_method": getattr(selector, "method", "custom"),
                            "selector_seed": getattr(selector, "last_seed", None),
                            "params": dict(params), "score": value})
    means = [totals[i] / counts[i] for i in range(len(parameter_grid))]
    best_i = max(range(len(means)), key=lambda i: means[i])
    return dict(parameter_grid[best_i]), records


def nested_group_grid_predict(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    parameter_grid: Sequence[Mapping[str, Any]],
    selector: Callable[[np.ndarray, np.ndarray, pd.DataFrame], Sequence[int]],
    feature_builder: Callable[[Sequence[int]], Sequence[int]],
    estimator: Any,
    *,
    score: Callable[[np.ndarray, np.ndarray], float],
    n_splits: int = 5,
    subject_key: str = "subject_id",
):
    """Nested LOSO for representations with multiple feature blocks per channel."""
    groups = metadata[subject_key].to_numpy()
    outer = []
    for fold, test_subject in enumerate(sorted(np.unique(groups).tolist()), start=1):
        tr, te = np.flatnonzero(groups != test_subject), np.flatnonzero(groups == test_subject)
        totals, counts = [0.0] * len(parameter_grid), [0] * len(parameter_grid)
        inner_audit = []
        for split_id, (itr, iva) in enumerate(grouped_splits(groups[tr], n_splits), start=1):
            fit_idx, val_idx = tr[itr], tr[iva]
            meta_fit = metadata.iloc[fit_idx].reset_index(drop=True)
            channels = select_channels_for_partition(
                X[fit_idx], y[fit_idx], meta_fit, selector,
                subject_key=subject_key, forbidden_subjects=set(groups[val_idx]),
            )
            feat_idx = _feature_indices(channels, X, feature_builder)
            for param_i, params in enumerate(parameter_grid):
                model = clone(estimator).set_params(**dict(params))
                model.fit(X[fit_idx][:, feat_idx], y[fit_idx])
                pred = model.predict(X[val_idx][:, feat_idx])
                totals[param_i] += float(score(y[val_idx], pred))
                counts[param_i] += 1
            inner_audit.append({"split": split_id, "train_subjects": sorted(set(groups[fit_idx])),
                                "validation_subjects": sorted(set(groups[val_idx])),
                                "selected_channels": channels})
        means = [totals[i] / counts[i] for i in range(len(parameter_grid))]
        best_i = max(range(len(means)), key=lambda i: means[i])
        best_params = dict(parameter_grid[best_i])
        outer_meta = metadata.iloc[tr].reset_index(drop=True)
        outer_channels = select_channels_for_partition(
            X[tr], y[tr], outer_meta, selector,
            subject_key=subject_key, forbidden_subjects={test_subject},
        )
        feat_idx = _feature_indices(outer_channels, X, feature_builder)
        final_model = clone(estimator).set_params(**best_params)
        final_model.fit(X[tr][:, feat_idx], y[tr])
        outer.append({"fold": fold, "test_subject": test_subject, "channels": outer_channels,
                      "feature_indices": feat_idx.tolist(), "best_params": best_params,
                      "y_true": y[te].copy(), "y_pred": final_model.predict(X[te][:, feat_idx]),
                      "inner_audit": inner_audit})
    return outer


def nested_loso(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    parameter_grid: Sequence[Mapping[str, Any]],
    selector: Callable[[np.ndarray, np.ndarray, pd.DataFrame], Sequence[int]],
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray, Mapping[str, Any]], np.ndarray],
    *,
    score: Callable[[np.ndarray, np.ndarray], float],
    n_inner_splits: int = 3,
    subject_key: str = "subject_id",
    feature_builder: Callable[[Sequence[int]], Sequence[int]] = None,
    representation: str = None,
) -> List[NestedFoldResult]:
    """Run complete outer LOSO with inner-only channel selection and tuning."""
    groups = metadata[subject_key].to_numpy()
    subjects = sorted(np.unique(groups).tolist())
    results: List[NestedFoldResult] = []
    for fold, test_subject in enumerate(subjects, start=1):
        tr = np.flatnonzero(groups != test_subject)
        te = np.flatnonzero(groups == test_subject)
        if not set(groups[tr]).isdisjoint(set(groups[te])) or set(groups[te]) != {test_subject}:
            raise AssertionError("Invalid outer LOSO partition")
        meta_tr = metadata.iloc[tr].reset_index(drop=True)
        best_params, audit = nested_parameter_search(
            X[tr], y[tr], meta_tr, parameter_grid, selector, fit_predict,
            score=score, n_splits=n_inner_splits, subject_key=subject_key,
            feature_builder=feature_builder, representation=representation,
        )
        channels = select_channels_for_partition(
            X[tr], y[tr], meta_tr, selector, subject_key=subject_key,
            forbidden_subjects={test_subject},
        )
        feat_idx = _feature_indices(channels, X, feature_builder, representation)
        y_pred = np.asarray(fit_predict(X[tr][:, feat_idx], y[tr], X[te][:, feat_idx], best_params))
        results.append(NestedFoldResult(fold, test_subject, channels, best_params,
                                        y[te].copy(), y_pred, audit))
    return results


def nested_oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    selector: Callable[[np.ndarray, np.ndarray, pd.DataFrame], Sequence[int]],
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray, Mapping[str, Any]], np.ndarray],
    params: Mapping[str, Any],
    *,
    n_splits: int = 3,
    subject_key: str = "subject_id",
    feature_builder: Callable[[Sequence[int]], Sequence[int]] = None,
    representation: str = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Generate subject-held-out predictions; each scored subject is excluded from selection and fit."""
    groups = metadata[subject_key].to_numpy()
    output = None
    records = []
    for split_id, (tr, va) in enumerate(grouped_splits(groups, n_splits), start=1):
        meta_tr = metadata.iloc[tr].reset_index(drop=True)
        ch = select_channels_for_partition(X[tr], y[tr], meta_tr, selector,
                                           subject_key=subject_key,
                                           forbidden_subjects=set(groups[va]))
        feat_idx = _feature_indices(ch, X, feature_builder, representation)
        pred = np.asarray(fit_predict(X[tr][:, feat_idx], y[tr], X[va][:, feat_idx], params))
        if output is None:
            output = np.empty((len(y),) + pred.shape[1:], dtype=pred.dtype)
        output[va] = pred
        records.append({"split": split_id, "train_subjects": sorted(set(groups[tr])),
                        "scored_subjects": sorted(set(groups[va])), "selected_channels": ch,
                        "feature_indices": feat_idx.tolist()})
    return output, records


def cross_fit_calibration(scores: np.ndarray, y: np.ndarray, groups: Sequence[Any],
                          calibrator_factory: Callable[[], Any], *, n_splits: int = 3):
    """Cross-fit a probability calibrator by subject and derive training quantiles.

    Calibration for a scored subject is fitted without that subject's scores or labels.
    Thresholds use only these cross-fitted training probabilities.
    """
    scores = np.asarray(scores)
    y = np.asarray(y)
    groups = np.asarray(groups)
    probs = np.empty_like(scores, dtype=np.float64)
    audit = []
    for split_id, (tr, va) in enumerate(grouped_splits(groups, n_splits), start=1):
        cal = calibrator_factory()
        cal.fit(scores[tr], y[tr])
        probs[va] = cal.predict_proba(scores[va])
        if not set(groups[tr]).isdisjoint(set(groups[va])):
            raise AssertionError("Calibration split contains subject overlap")
        audit.append({"split": split_id, "fit_subjects": sorted(set(groups[tr])),
                      "scored_subjects": sorted(set(groups[va]))})
    return probs, audit


def training_uncertainty_thresholds(probabilities: np.ndarray,
                                    coverages: Sequence[float]) -> Dict[float, float]:
    """Compute frozen max-probability uncertainty thresholds from training probabilities."""
    from src.selective_prediction import compute_max_probability_uncertainty
    uncertainty = compute_max_probability_uncertainty(probabilities)
    thresholds = {}
    for coverage in coverages:
        cov = float(coverage)
        if not 0.0 < cov <= 1.0:
            raise ValueError("Coverages must be in (0, 1]")
        thresholds[cov] = 1.0 if cov == 1.0 else float(np.percentile(uncertainty, cov * 100.0))
    return thresholds
