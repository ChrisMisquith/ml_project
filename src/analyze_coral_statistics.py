"""Subject-level statistical analysis for the six nested LOSO CORAL conditions.

This module consumes completed experiment outputs only. It does not load EEG data
or fit models. Subjects, rather than windows, are the independent statistical units.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t


CONDITIONS = (
    "no_adaptation",
    "target_only_zscoring",
    "mean_only_alignment",
    "covariance_only_alignment",
    "full_coral",
    "full_coral_lambda_sweep",
)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1")
EXPECTED_SUBJECT_COUNT = 15
OUTPUT_FILES = (
    "coral_paired_wilcoxon_holm.csv",
    "coral_subject_metric_confidence_intervals.csv",
    "coral_accuracy_per_subject.png",
    "coral_balanced_accuracy_per_subject.png",
    "coral_macro_f1_per_subject.png",
    "coral_session_handling_protocol.md",
    "coral_statistical_analysis_report.md",
)


def _subject_key(value) -> str:
    """Normalize numeric subject IDs consistently across CSV type inference."""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def load_subject_metrics(experiment_dir: Path,
                         conditions: Sequence[str] = CONDITIONS,
                         expected_subject_count: int = EXPECTED_SUBJECT_COUNT,
                         expected_subject_ids: Sequence[int] = tuple(range(1, 16)),
                         ) -> Dict[str, pd.DataFrame]:
    """Load and validate one row per held-out subject for every condition."""
    experiment_dir = Path(experiment_dir)
    expected_keys = {_subject_key(value) for value in expected_subject_ids}
    if len(expected_keys) != expected_subject_count:
        raise ValueError("expected_subject_ids must contain expected_subject_count unique IDs")
    loaded: Dict[str, pd.DataFrame] = {}
    required = {"test_subject", *METRICS}
    for condition in conditions:
        path = experiment_dir / condition / "nested_loso_subject_metrics.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing subject metrics for {condition}: {path}")
        frame = pd.read_csv(path)
        missing_columns = required - set(frame.columns)
        if missing_columns:
            raise ValueError(f"{path} is missing required columns: {sorted(missing_columns)}")
        frame = frame.copy()
        if frame["test_subject"].isna().any():
            raise ValueError(f"Condition {condition} contains null held-out subject IDs")
        frame["_subject_key"] = frame.test_subject.map(_subject_key)
        if frame["_subject_key"].duplicated().any():
            duplicates = sorted(frame.loc[frame["_subject_key"].duplicated(), "_subject_key"].unique())
            raise ValueError(f"Condition {condition} has duplicate held-out subjects: {duplicates}")
        actual_keys = set(frame["_subject_key"])
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing or extra:
            raise ValueError(
                f"Condition {condition} has incorrect held-out subject IDs; "
                f"missing={missing}, extra={extra}"
            )
        loaded[condition] = frame
    return loaded


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in original input order."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("p_values must be a finite one-dimensional sequence")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must lie in [0, 1]")
    count = len(values)
    if count == 0:
        return values.copy()
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    multipliers = count - np.arange(count)
    sorted_adjusted = np.maximum.accumulate(np.minimum(1.0, multipliers * sorted_values))
    adjusted = np.empty(count, dtype=float)
    adjusted[order] = sorted_adjusted
    return adjusted


def exact_wilcoxon_signed_rank(differences: Sequence[float]) -> Tuple[float, float]:
    """Exact two-sided signed-rank test by vectorized sign-flip enumeration.

    Wilcox's zero method removes zero differences. Average ranks preserve ties.
    With 15 subjects, the complete null has at most 2**15 sign patterns.
    """
    differences = np.asarray(differences, dtype=float)
    differences = differences[differences != 0]
    if not np.isfinite(differences).all():
        raise ValueError("paired differences must be finite")
    if len(differences) == 0:
        return 0.0, 1.0
    if len(differences) > 20:
        raise ValueError("Exact signed-rank enumeration is limited to 20 nonzero pairs")
    ranks = rankdata(np.abs(differences), method="average")
    observed_positive = float(ranks[differences > 0].sum())
    total_rank = float(ranks.sum())
    observed_statistic = min(observed_positive, total_rank - observed_positive)
    masks = np.arange(1 << len(ranks), dtype=np.uint32)[:, None]
    bits = ((masks >> np.arange(len(ranks), dtype=np.uint32)) & 1).astype(bool)
    positive_sums = bits @ ranks
    test_statistics = np.minimum(positive_sums, total_rank - positive_sums)
    p_value = float(np.count_nonzero(test_statistics <= observed_statistic + 1e-12) / len(test_statistics))
    return observed_statistic, p_value


def paired_wilcoxon_results(
    subject_metrics: Mapping[str, pd.DataFrame],
    conditions: Sequence[str] = CONDITIONS,
    metrics: Sequence[str] = METRICS,
) -> pd.DataFrame:
    """Pair each condition by subject and Holm-adjust all pairwise metric tests.

    Zero paired differences are dropped by Wilcox's zero method. The remaining
    signed-rank null distribution is enumerated exactly by sign flips, so ties
    in absolute differences are retained with average ranks. If all
    differences are zero, the result is W=0, p=1.
    Holm adjustment is applied once across all 15 condition pairs times 3 metrics
    (45 tests), controlling family-wise error for the complete comparison family.
    """
    rows = []
    for condition_a, condition_b in combinations(conditions, 2):
        a = subject_metrics[condition_a].set_index("_subject_key")
        b = subject_metrics[condition_b].set_index("_subject_key")
        if set(a.index) != set(b.index):
            raise ValueError(f"Cannot pair {condition_a} and {condition_b}: subject IDs differ")
        b = b.reindex(a.index)
        for metric in metrics:
            values_a = pd.to_numeric(a[metric], errors="raise").to_numpy(dtype=float)
            values_b = pd.to_numeric(b[metric], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values_a).all() or not np.isfinite(values_b).all():
                raise ValueError(f"Non-finite {metric} values in pair {condition_a}/{condition_b}")
            differences = values_a - values_b
            statistic, p_value = exact_wilcoxon_signed_rank(differences)
            rows.append({
                "condition_a": condition_a,
                "condition_b": condition_b,
                "metric": metric,
                "n_subjects": len(values_a),
                "wilcoxon_statistic": statistic,
                "p_value_raw": p_value,
                "p_value_holm": np.nan,
                "zero_difference_subjects": int(np.count_nonzero(differences == 0)),
            })
    results = pd.DataFrame(rows)
    results["p_value_holm"] = holm_adjust(results["p_value_raw"].to_numpy())
    return results


def subject_level_t_confidence_intervals(
    subject_metrics: Mapping[str, pd.DataFrame],
    conditions: Sequence[str] = CONDITIONS,
    metrics: Sequence[str] = METRICS,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Student-t intervals across subject-level metric values (not window rows)."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    rows = []
    alpha = 1.0 - confidence
    for condition in conditions:
        frame = subject_metrics[condition]
        for metric in metrics:
            values = pd.to_numeric(frame[metric], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {metric} values in {condition}")
            n = len(values)
            if n < 2:
                raise ValueError(f"At least two subjects are required for a CI: {condition}/{metric}")
            mean = float(np.mean(values))
            standard_deviation = float(np.std(values, ddof=1))
            half_width = float(t.ppf(1.0 - alpha / 2.0, df=n - 1) * standard_deviation / np.sqrt(n))
            rows.append({
                "condition": condition,
                "metric": metric,
                "n_subjects": n,
                "mean": mean,
                "standard_deviation": standard_deviation,
                "confidence_level": confidence,
                "ci_lower": mean - half_width,
                "ci_upper": mean + half_width,
                "ci_below_zero": bool(mean - half_width < 0.0),
                "ci_above_one": bool(mean + half_width > 1.0),
                "ci_outside_unit_interval": bool(mean - half_width < 0.0 or mean + half_width > 1.0),
                "method": "two-sided Student-t interval across subject-level values",
            })
    return pd.DataFrame(rows)


def _ordered_frames(subject_metrics: Mapping[str, pd.DataFrame],
                    conditions: Sequence[str]) -> Tuple[Tuple[str, ...], Dict[str, pd.DataFrame]]:
    keys = sorted(subject_metrics[conditions[0]]["_subject_key"].tolist(),
                  key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
    ordered = {}
    for condition in conditions:
        frame = subject_metrics[condition].set_index("_subject_key").reindex(keys)
        ordered[condition] = frame
    return tuple(keys), ordered


def plot_per_subject_metrics(subject_metrics: Mapping[str, pd.DataFrame], output_dir: Path,
                             conditions: Sequence[str] = CONDITIONS,
                             metrics: Sequence[str] = METRICS) -> Tuple[Path, ...]:
    """Save one grouped-bar plot per metric with a shared subject ordering."""
    output_dir = Path(output_dir)
    keys, ordered = _ordered_frames(subject_metrics, conditions)
    colors = plt.get_cmap("tab10").colors[:len(conditions)]
    paths = []
    x = np.arange(len(keys), dtype=float)
    bar_width = 0.8 / len(conditions)
    display_names = [name.replace("_", " ") for name in conditions]
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(15, 6.5))
        for condition_i, (condition, color) in enumerate(zip(conditions, colors)):
            values = ordered[condition][metric].to_numpy(dtype=float)
            offset = (condition_i - (len(conditions) - 1) / 2.0) * bar_width
            ax.bar(x + offset, values, width=bar_width, color=color,
                   label=display_names[condition_i], edgecolor="white", linewidth=0.35)
        ax.set_xticks(x, keys)
        ax.set_xlabel("Held-out subject")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Per-subject {metric.replace('_', ' ')} across six CORAL conditions")
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
        fig.tight_layout()
        path = output_dir / f"coral_{metric}_per_subject.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return tuple(paths)


def session_protocol_text() -> str:
    """Describe the inspected loader and primary-runner session handling."""
    return """# SEED-IV session handling in the primary six-condition protocol

The loader iterates sessions 1, 2 and 3, then subjects and trials. Every trial's
windows become rows in the feature matrix. Each metadata row retains
`subject_id`, `session_id`, `trial_id`, `window_id` and the trial label.

The corrected nested LOSO runner groups outer and inner splits by `subject_id`;
it does not split or score sessions separately. Thus all three sessions for an
outer held-out subject are pooled into one target feature matrix. Source features
from the outer-training subjects are also pooled across sessions. Source scaling,
target moments and CORAL covariances are computed over those pooled window rows.
The target adaptation is performed once per prediction call, not independently
per session. Target labels are not used by alignment.

The loader's session metadata also supports a separate `--session-sensitivity`
runner. It preserves the primary subject folds and carries session IDs through
inner validation, calibration and outer scoring. Pooled scope estimates one target
covariance from all target windows; session-wise scope estimates target covariance
separately per session and aligns each session to the pooled source covariance.
This optional sensitivity is separate from, and does not alter, the primary
six-condition protocol. Its outputs are written to a separate directory.
"""


def run_statistical_analysis(experiment_dir: Path,
                             output_dir: Path | None = None) -> Dict[str, pd.DataFrame]:
    """Create paired tests, subject-level CIs, plots and reports from saved results."""
    experiment_dir = Path(experiment_dir)
    output_dir = Path(output_dir) if output_dir is not None else experiment_dir / "statistical_analysis"
    existing = [name for name in OUTPUT_FILES if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite statistical analysis outputs: {existing}")
    subject_metrics = load_subject_metrics(experiment_dir)
    tests = paired_wilcoxon_results(subject_metrics)
    intervals = subject_level_t_confidence_intervals(subject_metrics)
    outside_intervals = intervals[intervals["ci_outside_unit_interval"]]
    if outside_intervals.empty:
        interval_warning = "No confidence intervals extend outside [0, 1]."
    else:
        descriptions = ", ".join(
            f"{row.condition}/{row.metric} (lower={row.ci_lower:.6g}, upper={row.ci_upper:.6g})"
            for row in outside_intervals.itertuples()
        )
        interval_warning = (
            "WARNING: the following unclipped confidence intervals extend outside [0, 1]: "
            + descriptions
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    tests.to_csv(output_dir / OUTPUT_FILES[0], index=False)
    intervals.to_csv(output_dir / OUTPUT_FILES[1], index=False)
    plot_per_subject_metrics(subject_metrics, output_dir)
    (output_dir / OUTPUT_FILES[5]).write_text(session_protocol_text(), encoding="utf-8")

    report_lines = [
        "# Six-condition CORAL statistical analysis", "",
        "## Statistical units and intervals", "",
        "Each of the 15 held-out subjects contributes one subject-level accuracy, "
        "balanced accuracy and macro-F1 value per condition. EEG windows are not "
        "treated as independent statistical samples.", "",
        "Confidence intervals are two-sided 95% Student-t intervals computed over "
        "the 15 subject-level values (mean ± t[0.975, 14] × subject SD/√15).", "",
        interval_warning, "",
        "## Paired tests", "",
        "All 15 pairwise condition comparisons are paired by held-out subject and "
        "use two-sided Wilcoxon signed-rank tests. Zero differences are omitted "
        "(Wilcox zero method); the remaining signed-rank null distribution is "
        "enumerated exactly by sign flips, retaining ties with average ranks. "
        "An all-zero pair is reported as statistic "
        "0 and p=1. Holm step-down correction is applied across all 45 tests "
        "(15 pairs × 3 metrics) as one family.", "",
        "## Confidence interval summary", "",
        intervals.to_string(index=False), "",
        "## Paired Wilcoxon results", "",
        tests.to_string(index=False), "",
        "Per-subject plots and the session-handling protocol are saved beside this report.",
    ]
    (output_dir / OUTPUT_FILES[6]).write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {"paired_tests": tests, "confidence_intervals": intervals}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze completed six-condition CORAL subject metrics")
    parser.add_argument("--experiment-dir", type=Path,
                        default=Path("outputs/correction2_coral_comparison"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    run_statistical_analysis(args.experiment_dir, args.output_dir)


if __name__ == "__main__":
    main()
