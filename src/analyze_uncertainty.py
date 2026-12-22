"""Uncertainty, calibration and selective-prediction analysis for nested LOSO outputs.

The module consumes saved predictions and source-subject cross-fitted calibration
rows. It never fits or selects a model and does not load the SEED-IV dataset.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.analyze_coral_statistics import CONDITIONS


COVERAGES = (0.5, 0.7, 0.8, 0.9, 1.0)
UNCERTAINTY_MEASURES = ("predictive_entropy", "max_probability_uncertainty", "margin_uncertainty")
ECE_BINS = 15
RANDOM_BASELINE_REPLICATES = 1000
OUTPUT_FILES = (
    "uncertainty_per_prediction.csv",
    "error_detection_metrics.csv",
    "calibration_ece_summary.csv",
    "calibration_distribution_diagnostic.csv",
    "risk_coverage_curves.csv",
    "risk_coverage_summary.csv",
    "random_abstention_comparison.csv",
    "nominal_vs_actual_coverage.csv",
    "threshold_calibration_comparison.csv",
    "uncertainty_analysis_report.md",
)


def _class_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    columns = [column for column in frame.columns if column.startswith(prefix)]
    def order(column):
        suffix = column[len(prefix):]
        return int(suffix) if suffix.isdigit() else suffix
    return sorted(columns, key=order)


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def uncertainty_from_probabilities(probabilities: np.ndarray) -> Dict[str, np.ndarray]:
    """Calculate entropy, top probability and top-two margin per row."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("probabilities must be a 2D matrix with at least two classes")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    totals = probabilities.sum(axis=1)
    if np.any(totals <= 0):
        raise ValueError("each probability row must have positive total mass")
    probabilities = probabilities / totals[:, None]
    top_two = np.partition(probabilities, -2, axis=1)[:, -2:]
    maximum = top_two[:, 1]
    margin = top_two[:, 1] - top_two[:, 0]
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-15, 1.0)), axis=1)
    return {
        "predictive_entropy": entropy,
        "maximum_probability": maximum,
        "max_probability_uncertainty": 1.0 - maximum,
        "margin": margin,
        "margin_uncertainty": 1.0 - margin,
    }


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray,
                               n_bins: int = ECE_BINS) -> float:
    """Top-label ECE with equal-width bins on [0, 1]."""
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if probabilities.ndim != 2 or len(probabilities) != len(labels) or n_bins < 1:
        raise ValueError("probabilities, labels or n_bins have invalid shape/value")
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bin_index in range(n_bins):
        if bin_index == n_bins - 1:
            mask = (confidence >= edges[bin_index]) & (confidence <= edges[bin_index + 1])
        else:
            mask = (confidence >= edges[bin_index]) & (confidence < edges[bin_index + 1])
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(ece)


def reliability_bins(probabilities: np.ndarray, labels: np.ndarray,
                     n_bins: int = ECE_BINS) -> pd.DataFrame:
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for bin_index in range(n_bins):
        mask = ((confidence >= edges[bin_index]) &
                (confidence <= edges[bin_index + 1] if bin_index == n_bins - 1
                 else confidence < edges[bin_index + 1]))
        rows.append({
            "bin": bin_index,
            "lower": edges[bin_index],
            "upper": edges[bin_index + 1],
            "count": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()) if np.any(mask) else np.nan,
            "accuracy": float(correct[mask].mean()) if np.any(mask) else np.nan,
        })
    return pd.DataFrame(rows)


def error_detection_metrics(errors: np.ndarray, uncertainty: np.ndarray) -> Dict[str, float]:
    """Treat incorrect predictions as positive examples; larger scores mean riskier."""
    errors = np.asarray(errors, dtype=bool)
    uncertainty = np.asarray(uncertainty, dtype=float)
    prevalence = float(errors.mean()) if len(errors) else np.nan
    if len(errors) == 0 or len(np.unique(errors)) < 2:
        auroc = np.nan
    else:
        auroc = float(roc_auc_score(errors, uncertainty))
    auprc = (float(average_precision_score(errors, uncertainty))
             if np.any(errors) else np.nan)
    return {"auroc": auroc, "auprc": auprc, "error_prevalence": prevalence,
            "no_skill_auprc": prevalence}


def risk_coverage_curve(errors: np.ndarray, uncertainty: np.ndarray) -> Tuple[pd.DataFrame, float]:
    """Sort least-uncertain first and calculate selective risk and trapezoidal AURC."""
    errors = np.asarray(errors, dtype=bool)
    uncertainty = np.asarray(uncertainty, dtype=float)
    if len(errors) != len(uncertainty) or len(errors) == 0:
        raise ValueError("errors and uncertainty must have the same nonzero length")
    order = np.argsort(uncertainty, kind="stable")
    cumulative_errors = np.cumsum(errors[order])
    accepted = np.arange(1, len(errors) + 1)
    coverage = accepted / len(errors)
    risk = cumulative_errors / accepted
    frame = pd.DataFrame({"accepted_count": accepted, "coverage": coverage, "risk": risk})
    aurc = float(np.trapezoid(np.r_[0.0, risk], np.r_[0.0, coverage]))
    return frame, aurc


def source_subject_max_threshold(calibration_uncertainty: pd.DataFrame,
                                 nominal_subject_coverage: float) -> Tuple[float, int, int]:
    """Finite-sample conformal-style rank threshold over source subject maxima.

    One maximum uncertainty score is used per cross-fitted source subject. This
    targets the event that all windows for a new subject are accepted. It is not
    a formal guarantee when source and target subjects/models are nonexchangeable.
    """
    if not 0.0 < nominal_subject_coverage <= 1.0:
        raise ValueError("nominal_subject_coverage must lie in (0, 1]")
    if not {"calibration_subject", "u_max"}.issubset(calibration_uncertainty.columns):
        raise ValueError("calibration input requires calibration_subject and u_max")
    subject_scores = calibration_uncertainty.groupby("calibration_subject", sort=False)["u_max"].max()
    values = np.sort(subject_scores.to_numpy(dtype=float))
    n_subjects = len(values)
    if n_subjects == 0:
        raise ValueError("at least one source calibration subject is required")
    rank = int(np.ceil((n_subjects + 1) * nominal_subject_coverage))
    threshold = float(values[rank - 1]) if rank <= n_subjects else float("inf")
    return threshold, rank, n_subjects


def random_abstention_baseline(errors: np.ndarray, coverages: Sequence[float] = COVERAGES,
                               seed: int = 42,
                               replicates: int = RANDOM_BASELINE_REPLICATES) -> pd.DataFrame:
    """Monte Carlo sample-level random-retention risk baseline."""
    errors = np.asarray(errors, dtype=bool)
    if len(errors) == 0 or replicates < 1:
        raise ValueError("errors must be nonempty and replicates positive")
    rng = np.random.default_rng(seed)
    rows = []
    for coverage in coverages:
        count = max(1, int(np.ceil(float(coverage) * len(errors))))
        risks = np.empty(replicates, dtype=float)
        for replicate in range(replicates):
            selected = rng.choice(len(errors), size=count, replace=False)
            risks[replicate] = errors[selected].mean()
        rows.append({
            "nominal_coverage": float(coverage),
            "actual_coverage": count / len(errors),
            "mean_random_risk": float(risks.mean()),
            "std_random_risk": float(risks.std(ddof=1)) if replicates > 1 else 0.0,
            "error_prevalence": float(errors.mean()),
            "replicates": replicates,
            "seed": seed,
        })
    return pd.DataFrame(rows)


def _prediction_frame(condition_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    predictions_path = condition_dir / "nested_loso_predictions.csv"
    calibration_path = condition_dir / "nested_loso_calibration_predictions.csv"
    if not predictions_path.is_file() or not calibration_path.is_file():
        raise FileNotFoundError(
            f"Condition directory must contain both prediction files: {predictions_path}, {calibration_path}"
        )
    test = pd.read_csv(predictions_path)
    calibration = pd.read_csv(calibration_path)
    score_cols = _class_columns(test, "decision_score_class_")
    prob_cols = _class_columns(test, "probability_class_")
    raw_prob_cols = _class_columns(calibration, "raw_probability_class_")
    cal_prob_cols = _class_columns(calibration, "probability_class_")
    cal_score_cols = _class_columns(calibration, "decision_score_class_")
    required = {"fold", "test_subject", "sample_index", "session_id", "true_label", "predicted_label"}
    if not required.issubset(test.columns):
        raise ValueError(f"{predictions_path} lacks required fields: {sorted(required - set(test.columns))}")
    if not {"fold", "outer_test_subject", "calibration_subject", "sample_index", "session_id", "true_label"}.issubset(calibration.columns):
        raise ValueError(f"{calibration_path} lacks calibration identifiers")
    if not score_cols or not prob_cols or not raw_prob_cols or not cal_prob_cols or not cal_score_cols:
        raise ValueError(f"{condition_dir} lacks saved score/probability details")
    test = test.copy()
    calibration = calibration.copy()
    test["condition"] = condition_dir.name
    calibration["condition"] = condition_dir.name
    test["error"] = test.predicted_label.to_numpy() != test.true_label.to_numpy()
    test["raw_probability_matrix"] = list(_softmax(test[score_cols].to_numpy(dtype=float)))
    test["calibrated_probability_matrix"] = list(test[prob_cols].to_numpy(dtype=float))
    calibration["raw_probability_matrix"] = list(calibration[raw_prob_cols].to_numpy(dtype=float))
    calibration["calibrated_probability_matrix"] = list(calibration[cal_prob_cols].to_numpy(dtype=float))
    calibration["maximum_probability"] = np.vstack(
        calibration.calibrated_probability_matrix.to_numpy()
    ).max(axis=1)
    calibration["raw_score_rms"] = np.sqrt(np.mean(calibration[cal_score_cols].to_numpy(dtype=float) ** 2, axis=1))
    test["raw_score_rms"] = np.sqrt(np.mean(test[score_cols].to_numpy(dtype=float) ** 2, axis=1))
    return test, calibration


def _probability_stages(frame: pd.DataFrame):
    raw = np.vstack(frame.raw_probability_matrix.to_numpy())
    calibrated = np.vstack(frame.calibrated_probability_matrix.to_numpy())
    labels = frame.true_label.to_numpy(dtype=int)
    return (("before_temperature_scaling", raw, labels),
            ("after_temperature_scaling", calibrated, labels))


def run_uncertainty_analysis(experiment_dir: Path,
                             output_dir: Path | None = None,
                             seed: int = 42) -> Dict[str, pd.DataFrame]:
    experiment_dir = Path(experiment_dir)
    output_dir = Path(output_dir) if output_dir is not None else experiment_dir / "uncertainty_analysis"
    existing = [name for name in (*OUTPUT_FILES,
                                  "calibration_reliability_diagrams",
                                  *(f"risk_coverage_{condition}.png" for condition in CONDITIONS))
                if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite uncertainty outputs: {existing}")
    test_by_condition = {}
    calibration_by_condition = {}
    for condition in CONDITIONS:
        test, calibration = _prediction_frame(experiment_dir / condition)
        test_by_condition[condition] = test
        calibration_by_condition[condition] = calibration

    per_prediction_rows = []
    error_rows = []
    ece_rows = []
    mismatch_rows = []
    curve_rows = []
    risk_summary_rows = []
    random_rows = []
    existing_threshold_rows = []
    group_threshold_rows = []
    reliability_dir = output_dir / "calibration_reliability_diagrams"

    for condition in CONDITIONS:
        test = test_by_condition[condition]
        calibration = calibration_by_condition[condition]
        for frame_name, frame in (("outer_test", test), ("source_crossfit", calibration)):
            for stage_name, probabilities, labels in _probability_stages(frame):
                uncertainty = uncertainty_from_probabilities(probabilities)
                prediction = probabilities.argmax(axis=1)
                errors = prediction != labels
                fold_values = frame.fold.to_numpy()
                for fold in list(pd.unique(fold_values)) + ["all"]:
                    mask = np.ones(len(frame), dtype=bool) if fold == "all" else fold_values == fold
                    if not np.any(mask):
                        continue
                    ece_rows.append({
                        "condition": condition, "data": frame_name, "stage": stage_name,
                        "fold": fold, "n_predictions": int(mask.sum()),
                        "ece": expected_calibration_error(probabilities[mask], labels[mask]),
                    })
                if frame_name == "outer_test":
                    for uncertainty_name in UNCERTAINTY_MEASURES:
                        for fold in list(pd.unique(fold_values)) + ["all"]:
                            mask = np.ones(len(frame), dtype=bool) if fold == "all" else fold_values == fold
                            fold_metrics = error_detection_metrics(errors[mask], uncertainty[uncertainty_name][mask])
                            error_rows.append({
                                "condition": condition, "fold": fold,
                                "probability_stage": stage_name,
                                "uncertainty_measure": uncertainty_name,
                                "positive_class": "incorrect_prediction",
                                "n_predictions": int(mask.sum()), **fold_metrics,
                            })
                    if stage_name == "after_temperature_scaling":
                        test = test.copy()
                        for key, values in uncertainty.items():
                            test[key] = values
                        test["error"] = errors

        # Calibration-scale diagnostic: descriptive only, no null hypothesis or guarantee.
        for fold in sorted(test.fold.unique()):
            outer_fold = test[test.fold == fold]
            source_fold = calibration[calibration.fold == fold]
            source_rms = float(source_fold.raw_score_rms.mean())
            target_rms = float(outer_fold.raw_score_rms.mean())
            mismatch_rows.append({
                "condition": condition, "fold": int(fold),
                "source_crossfit_score_rms_mean": source_rms,
                "outer_test_score_rms_mean": target_rms,
                "outer_to_source_score_rms_ratio": (target_rms / source_rms if source_rms else np.nan),
                "source_crossfit_max_probability_mean": float(source_fold.maximum_probability.mean()),
                "outer_test_max_probability_mean": float(outer_fold.maximum_probability.mean()),
            })

        # Build per-prediction uncertainty fields from calibrated probabilities.
        test = test.copy()
        calibrated_uncertainty = uncertainty_from_probabilities(
            np.vstack(test.calibrated_probability_matrix.to_numpy())
        )
        raw_uncertainty = uncertainty_from_probabilities(np.vstack(test.raw_probability_matrix.to_numpy()))
        for key, values in calibrated_uncertainty.items():
            test[key] = values
        for key, values in raw_uncertainty.items():
            test[f"raw_{key}"] = values
        per_prediction_rows.extend(test.drop(columns=["raw_probability_matrix", "calibrated_probability_matrix"]).to_dict("records"))

        # Error detection uses incorrect predictions as positive examples.
        errors = test.error.to_numpy(dtype=bool)
        for measure in UNCERTAINTY_MEASURES:
            curve, aurc = risk_coverage_curve(errors, test[measure].to_numpy())
            curve.insert(0, "uncertainty_measure", measure)
            curve.insert(0, "condition", condition)
            curve_rows.extend(curve.to_dict("records"))
            for coverage in COVERAGES:
                accepted_count = max(1, int(np.ceil(coverage * len(test))))
                order = np.argsort(test[measure].to_numpy(), kind="stable")
                selected = order[:accepted_count]
                risk = float(errors[selected].mean())
                risk_summary_rows.append({
                    "condition": condition, "uncertainty_measure": measure,
                    "nominal_coverage": coverage,
                    "actual_coverage": accepted_count / len(test),
                    "selective_accuracy": 1.0 - risk, "selective_risk": risk,
                    "aurc": aurc, "n_predictions": len(test),
                })
            baseline = random_abstention_baseline(errors, seed=seed, replicates=RANDOM_BASELINE_REPLICATES)
            baseline.insert(0, "condition", condition)
            baseline.insert(1, "uncertainty_measure", measure)
            random_rows.extend(baseline.to_dict("records"))

        for coverage in COVERAGES:
            flag = f"accepted_at_{int(coverage * 100)}pct_training_threshold"
            if flag not in test.columns:
                continue
            accepted = test[flag].to_numpy(dtype=bool)
            existing_threshold_rows.append({
                "condition": condition, "fold": "all", "method": "existing_source_window_quantile",
                "nominal_coverage": coverage, "actual_window_coverage": float(accepted.mean()),
                "subject_all_accepted_rate": float(
                    test.assign(_accepted=accepted).groupby("test_subject")["_accepted"].all().mean()
                ),
            })
            for fold, fold_frame in test.groupby("fold", sort=True):
                fold_accepted = fold_frame[flag].to_numpy(dtype=bool)
                existing_threshold_rows.append({
                    "condition": condition, "fold": int(fold), "method": "existing_source_window_quantile",
                    "nominal_coverage": coverage, "actual_window_coverage": float(fold_accepted.mean()),
                    "subject_all_accepted_rate": float(fold_accepted.all()),
                })

        # Subject-grouped source threshold: one maximum uncertainty score per source subject.
        for fold, outer_frame in test.groupby("fold", sort=True):
            source_frame = calibration[calibration.fold == fold].copy()
            source_uncertainty = uncertainty_from_probabilities(
                np.vstack(source_frame.calibrated_probability_matrix.to_numpy())
            )["max_probability_uncertainty"]
            source_frame["u_max"] = source_uncertainty
            target_uncertainty = uncertainty_from_probabilities(
                np.vstack(outer_frame.calibrated_probability_matrix.to_numpy())
            )["max_probability_uncertainty"]
            for coverage in COVERAGES:
                threshold, rank, n_cal_subjects = source_subject_max_threshold(source_frame, coverage)
                accepted = target_uncertainty <= threshold
                group_threshold_rows.append({
                    "condition": condition, "fold": int(fold),
                    "outer_test_subject": outer_frame.test_subject.iloc[0],
                    "method": "source_subject_max_conformal_style",
                    "nominal_subject_coverage": coverage,
                    "calibration_subjects": n_cal_subjects,
                    "conformal_rank": rank,
                    "threshold": threshold,
                    "actual_window_coverage": float(accepted.mean()),
                    "subject_all_accepted": bool(accepted.all()),
                })

        # Outer-test reliability diagrams: labels are used only for evaluation.
        reliability_dir.mkdir(parents=True, exist_ok=True)
        for stage_name, probabilities, labels in _probability_stages(test):
            bins = reliability_bins(probabilities, labels)
            fig, ax = plt.subplots(figsize=(6.5, 6))
            occupied = bins[bins["count"] > 0]
            ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
            ax.plot(occupied.mean_confidence, occupied.accuracy, marker="o", linewidth=1.5,
                    label=f"{stage_name.replace('_', ' ')}")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence",
                   ylabel="Observed accuracy", title=f"{condition}: reliability")
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(reliability_dir / f"reliability_{condition}_{stage_name}.png", dpi=160)
            plt.close(fig)

        # Risk-coverage plot with random-abstention risk baseline.
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for measure in UNCERTAINTY_MEASURES:
            measure_curve = pd.DataFrame([row for row in curve_rows
                                          if row["condition"] == condition and
                                          row["uncertainty_measure"] == measure])
            ax.plot(measure_curve.coverage, measure_curve.risk, label=measure.replace("_", " "))
        prevalence = float(errors.mean())
        ax.axhline(prevalence, linestyle="--", color="black", label="Random abstention")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Coverage", ylabel="Selective risk",
               title=f"{condition}: risk-coverage")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"risk_coverage_{condition}.png", dpi=160)
        plt.close(fig)

    per_predictions = pd.DataFrame(per_prediction_rows)
    error_table = pd.DataFrame(error_rows)
    ece_table = pd.DataFrame(ece_rows)
    mismatch_table = pd.DataFrame(mismatch_rows)
    curve_table = pd.DataFrame(curve_rows)
    risk_summary = pd.DataFrame(risk_summary_rows)
    random_table = pd.DataFrame(random_rows)
    existing_table = pd.DataFrame(existing_threshold_rows)
    group_table = pd.DataFrame(group_threshold_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        OUTPUT_FILES[0]: per_predictions,
        OUTPUT_FILES[1]: error_table,
        OUTPUT_FILES[2]: ece_table,
        OUTPUT_FILES[3]: mismatch_table,
        OUTPUT_FILES[4]: curve_table,
        OUTPUT_FILES[5]: risk_summary,
        OUTPUT_FILES[6]: random_table,
        OUTPUT_FILES[7]: existing_table,
        OUTPUT_FILES[8]: group_table,
    }
    for filename, frame in tables.items():
        frame.to_csv(output_dir / filename, index=False)
    mean_source_ece = ece_table.query("data == 'source_crossfit' and stage == 'after_temperature_scaling'").ece.mean()
    mean_test_ece = ece_table.query("data == 'outer_test' and stage == 'after_temperature_scaling'").ece.mean()
    mean_score_ratio = mismatch_table.outer_to_source_score_rms_ratio.replace([np.inf, -np.inf], np.nan).mean()
    old_50 = existing_table[
        (existing_table.method == "existing_source_window_quantile") &
        (existing_table.nominal_coverage == 0.5) &
        (existing_table.fold == "all")
    ]
    old_50_text = (f"Across conditions, mean realized window coverage at nominal 50% was {old_50.actual_window_coverage.mean():.3f}."
                   if len(old_50) else "The existing nominal 50% threshold flags were unavailable.")
    report = f"""# Uncertainty and selective prediction analysis

## Definitions and evaluation boundary

Incorrect predictions are the positive class for error detection. Higher entropy,
higher `1 - maximum_probability`, and higher `1 - margin` indicate greater uncertainty.
The margin is the highest minus second-highest calibrated class probability.
Entropy uses natural logarithms. AUROC/AUPRC and calibration metrics use outer-test
labels only for evaluation after predictions are fixed; labels are never used to fit
temperature or thresholds.

## Calibration and score-distribution diagnostic

Temperature fitting uses source-subject cross-fitted scores only. Reliability and ECE
are reported both on source cross-fitted predictions and outer-test predictions, before
and after temperature scaling. Mean source cross-fitted ECE after scaling was
{mean_source_ece:.4f}; mean outer-test ECE after scaling was {mean_test_ece:.4f}.
The mean outer-to-source raw decision-score RMS ratio was {mean_score_ratio:.4f}.
These descriptive differences can indicate a distribution shift, but they do not by
themselves establish statistical significance or calibration reliability. Source OOF
models use smaller source subsets and subset-specific selections; outer models use all
outer-training subjects. This remains a calibration transfer limitation.

## Existing nominal coverage behavior

{old_50_text} The existing threshold is a pooled-window source quantile applied to
outer-target uncertainty. Differences from nominal coverage can arise because the
outer target uncertainty distribution differs from source cross-fitted calibration;
percentile interpolation and ties at the threshold can also affect realized counts.
The actual coverage tables preserve the existing method as a baseline.

## Subject-grouped source threshold

The additional threshold uses one calibration score per source subject: the maximum
cross-fitted `1 - maximum_probability` over that subject's windows. The finite-sample
rank is `ceil((m + 1) * nominal_subject_coverage)` over `m` source subjects. This is
conformal-style and targets whole-subject acceptance under exchangeability. It is not a formal guarantee here:
target/source exchangeability is doubtful under domain shift,
and source cross-fitted models are trained on fewer subjects than the final outer model.
The report therefore labels outer results empirical and includes both window coverage
and all-windows-accepted subject rate. It does not claim prediction correctness or risk
control. No target-only quantile is used.

## Selective prediction

Risk-coverage curves sort predictions by uncertainty and compute error rate among the
least-uncertain retained predictions. AURC is trapezoidal area over empirical coverage.
The random-abstention baseline is Monte Carlo sample-level random retention; its expected
risk is the error prevalence. Per-subject/fold outputs and nominal-versus-actual tables
are in the adjacent CSVs. Windows are descriptive prediction units, not independent
subjects for statistical inference.

## Outputs

Per-prediction uncertainty, error-detection AUROC/AUPRC with prevalence baselines,
ECE summaries, score-scale diagnostics, reliability diagrams, risk-coverage curves,
random-abstention results, and both threshold methods are saved in this directory.
"""
    (output_dir / OUTPUT_FILES[9]).write_text(report, encoding="utf-8")
    return {"per_predictions": per_predictions, "error_detection": error_table,
            "ece": ece_table, "mismatch": mismatch_table, "risk_curves": curve_table,
            "risk_summary": risk_summary, "random_abstention": random_table,
            "existing_thresholds": existing_table, "group_thresholds": group_table}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze saved nested LOSO uncertainty outputs")
    parser.add_argument("--experiment-dir", type=Path,
                        default=Path("outputs/correction2_coral_comparison"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_uncertainty_analysis(args.experiment_dir, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
