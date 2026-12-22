"""Leakage-safe physical-channel ablation under the corrected fixed-parameter LOSO protocol."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.channel_features import slice_channel_features
from src.channel_selection import (
    select_random_channels, select_predictive_importance_channels,
    select_stability_aware_channels, select_variance_channels, select_anova_channels,
)
from src.data_loader import load_config, load_seed_iv_dataset
from src.metrics import compute_classification_metrics
from src.preprocessing import create_baseline_pipeline
from src.subject_split import get_loso_splits

DEFAULT_OUTPUT_DIR = Path("outputs/ablation/channel_selection")
BUDGETS = (8, 16, 32, 48, 62)
METHODS = ("all_62", "random", "predictive_importance", "stability_aware", "variance", "anova")
METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


def evaluate_channel_ablation(config_path="config.yaml", output_dir=DEFAULT_OUTPUT_DIR,
                              random_replicates=10, random_seed=4200, model_c=None,
                              cache_size=1000):
    """Run comparable outer LOSO conditions and write all artifacts to a new directory."""
    if random_replicates < 10:
        raise ValueError("At least 10 independent random replicates are required")
    config = load_config(config_path)
    # Fixed corrected-evaluator default; configurable without changing the historical evaluator.
    if model_c is None:
        model_c = float(config.get("channel_ablation", {}).get("svm_c", 1.0))
    dataset = load_seed_iv_dataset(config=config)
    X, y, metadata, channel_names = dataset.X, dataset.y, dataset.metadata, dataset.channels
    folds, selected_rows, random_rows = [], [], []

    for fold, test_subject, train_idx, test_idx in get_loso_splits(metadata, "subject_id"):
        train_meta = metadata.iloc[train_idx].reset_index(drop=True)
        assert test_subject not in set(train_meta.subject_id)
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        for budget in BUDGETS:
            # At budget 32 include the requested full montage reference. Budget 62
            # likewise has a single full-montage condition because selectors coincide.
            deterministic = {"all_62": list(range(62))} if budget in (32, 62) else {}
            if budget < 62:
                det_seed = random_seed + fold * 1000 + budget
                deterministic["predictive_importance"] = select_predictive_importance_channels(
                    X_train, y_train, train_meta, budget, n_splits=3, seed=det_seed)[0]
                deterministic["stability_aware"] = select_stability_aware_channels(
                    X_train, y_train, train_meta, budget, n_splits=3, seed=det_seed)[0]
                deterministic["variance"] = select_variance_channels(X_train, budget)[0]
                deterministic["anova"] = select_anova_channels(X_train, y_train, budget)[0]
            conditions = [(m, None, chs) for m, chs in deterministic.items()]
            if budget < 62:
                for rep in range(random_replicates):
                    seed = random_seed + fold * 1_000_000 + budget * 1000 + rep
                    chs = select_random_channels(budget, seed=seed)
                    random_rows.append({"fold": fold, "test_subject": test_subject, "budget": budget,
                                        "replicate": rep + 1, "seed": seed,
                                        "selected_channels": ",".join(channel_names[c] for c in chs)})
                    conditions.append(("random", rep + 1, chs))
            for method, replicate, channels in conditions:
                expected_count = 62 if method == "all_62" else budget
                assert len(channels) == expected_count and len(set(channels)) == expected_count
                # Selection above sees outer-training rows only. The scaler is pipeline-fitted
                # on outer-training rows only; held-out labels are used only for scoring.
                Xtr, _ = slice_channel_features(X_train, channels)
                Xte, _ = slice_channel_features(X_test, channels)
                pipe = create_baseline_pipeline(C=model_c, gamma="scale", cache_size=cache_size)
                pipe.fit(Xtr, y_train)
                pred = pipe.predict(Xte)
                scores = compute_classification_metrics(y_test, pred)
                row = {"fold": fold, "test_subject": test_subject, "method": method,
                       "budget": budget, "channels_count": expected_count, "replicate": replicate,
                       "selected_channels": ",".join(channel_names[c] for c in channels),
                       **{m: scores[m] for m in METRICS}}
                folds.append(row)
                selected_rows.append({"fold": fold, "test_subject": test_subject, "method": method,
                                      "budget": budget, "replicate": replicate,
                                      "selected_channels": row["selected_channels"]})
        print(f"Completed LOSO fold {fold}/15 (subject {test_subject})", flush=True)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fold_df = pd.DataFrame(folds)
    random_df = fold_df[fold_df.method == "random"].copy()
    subject_df = fold_df.groupby(["method", "budget", "test_subject"], as_index=False)[list(METRICS)].mean()
    summary_rows = []
    for (method, budget), group in subject_df.groupby(["method", "budget"]):
        rec = {"method": method, "budget": budget}
        for metric in METRICS:
            rec[f"{metric}_mean"] = group[metric].mean()
            rec[f"{metric}_std"] = group[metric].std()
        summary_rows.append(rec)
    # Random replicate variation is first summarized within each held-out subject;
    # report the mean and SD of those replicate distributions across subjects.
    random_subject = random_df.groupby(["budget", "test_subject"])[list(METRICS)].agg(["mean", "std"]).reset_index()
    for budget, group in random_subject.groupby("budget"):
        rec = {"method": "random", "budget": budget, "random_replicates": random_replicates}
        for metric in METRICS:
            rec[f"{metric}_mean"] = group[(metric, "mean")].mean()
            rec[f"{metric}_std"] = group[(metric, "mean")].std()
            rec[f"{metric}_replicate_mean"] = group[(metric, "mean")].mean()
            rec[f"{metric}_replicate_std"] = group[(metric, "std")].mean()
        summary_rows.append(rec)
    summary = pd.DataFrame(summary_rows)
    fold_df.to_csv(out / "channel_ablation_fold_metrics.csv", index=False)
    subject_df.to_csv(out / "channel_ablation_subject_metrics.csv", index=False)
    summary.to_csv(out / "channel_ablation_summary.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(out / "channel_ablation_selected_channels.csv", index=False)
    random_df.to_csv(out / "channel_ablation_random_replicates.csv", index=False)

    plot_df = subject_df.groupby(["method", "budget"])[list(METRICS)].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 6))
    for method, group in plot_df.groupby("method"):
        ax.plot(group.budget, group.accuracy, marker="o", label=method)
    ax.set(xlabel="Physical EEG channels", ylabel="Mean subject accuracy", xticks=BUDGETS,
           title="Channel selection ablation (outer LOSO)")
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out / "channel_ablation_performance.png", dpi=180); plt.close(fig)

    at32 = summary[summary.budget == 32].sort_values("accuracy_mean", ascending=False)
    result_columns = ["method", "accuracy_mean", "accuracy_std", "balanced_accuracy_mean", "macro_f1_mean"]
    formatted_results = "| Method | Accuracy mean | Accuracy SD | Balanced accuracy mean | Macro-F1 mean |\n"
    formatted_results += "|---|---:|---:|---:|---:|\n"
    for _, result in at32[result_columns].iterrows():
        formatted_results += (f"| {result.method} | {result.accuracy_mean:.4f} | {result.accuracy_std:.4f} | "
                              f"{result.balanced_accuracy_mean:.4f} | {result.macro_f1_mean:.4f} |\n")
    stable_row = at32[at32.method == "stability_aware"]
    top_row = at32.iloc[0]
    if len(stable_row):
        stable_acc = float(stable_row.iloc[0].accuracy_mean)
        stable_statement = (f"At 32 channels, stability-aware mean subject accuracy is {stable_acc:.4f}; "
                            f"the highest method is {top_row.method} at {float(top_row.accuracy_mean):.4f}. "
                            f"Stability-aware is {'the highest' if top_row.method == 'stability_aware' else 'not the highest'} "
                            "by mean subject accuracy in this run.")
    else:
        stable_statement = "The 32-channel stability result is unavailable; no comparison is made."
    report = f"""# Channel selection ablation

## Experimental setup

SEED-IV was evaluated with the existing 15-fold outer leave-one-subject-out splits. Channel
budgets were {', '.join(map(str, BUDGETS))}. The 32-channel comparison includes all 62 as the
reference plus random, predictive-importance, stability-aware, variance, and ANOVA selections.
Random selection used {random_replicates} separately seeded subsets per fold and budget.
Each physical channel retained all five frequency-band features. Variance and ANOVA selection,
grouped predictive importance, and stability selection used outer-training subjects only.
StandardScaler and the classifier were fitted on outer-training rows only.

Classifier: RBF SVC, C={model_c:g}, gamma=scale. This follows the existing corrected channel
performance evaluator's fixed-parameter protocol; it is **not nested hyperparameter tuning**.
The C=0.001 manuscript references located in project documentation concern LinearSVC in CORAL /
wide-margin experiments, whereas this ablation uses the corrected evaluator's RBF SVC (C=1.0).
These are distinct protocols and this ablation does not silently substitute one for the other.
Coordinate with the separately developed corrected nested LOSO implementation before accepting
these results for the final paper.

## Results

At 32 physical channels, the mean and standard deviation of per-subject accuracy, plus mean
balanced accuracy and macro-F1, are:

{formatted_results}

{stable_statement}

Random replicate distributions are summarized separately in `channel_ablation_summary.csv`;
individual fold-replicate results and selected subsets are in
`channel_ablation_random_replicates.csv` and `channel_ablation_selected_channels.csv`.

## Limitations

Results depend on the fixed SVC setting and current feature representation. Random replicate
variation is within each outer fold; the same random subset is not reused across folds. Subject
metrics are the primary aggregation unit. Stability's name refers to its grouped-inner-split
ranking criterion, and does not guarantee better held-out performance.
"""
    (out / "channel_ablation_report.md").write_text(report, encoding="utf-8")
    return {"fold_metrics": fold_df, "subject_metrics": subject_df, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--random-replicates", type=int, default=10)
    parser.add_argument("--random-seed", type=int, default=4200)
    parser.add_argument("--svm-c", type=float, default=None)
    args = parser.parse_args()
    evaluate_channel_ablation(args.config, args.output_dir, args.random_replicates,
                              args.random_seed, args.svm_c)
