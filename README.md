# EEG emotion recognition with stable channel selection and uncertainty-aware prediction

**A nested leave-one-subject-out study on SEED-IV**

[Proposed model](PROPOSED.md) · [Baseline](BASELINE.md) · [Methods](BASELINE_METHODS.md) · [Reproduction guide](RUN.md) · [Source code](src)

We tested whether a classifier trained on 14 people can recognize four emotions in an unseen participant using 32 of 62 EEG electrodes. The **proposed model achieved 55.49% accuracy**, compared with **53.54% for the baseline**. Both predicted every one of the 37,575 windows across 15 participants.

## What changed?

The baseline applies correlation alignment (CORAL) to several validation participants together. At test time it receives one person at a time. The proposed model aligns each validation participant separately when choosing the SVM and CORAL settings. That makes validation more closely resemble the final test.

| All-window metric | Baseline | Proposed model |
|---|---:|---:|
| Correct predictions | 20,116 | 20,850 |
| **Accuracy** | **53.54%** | **55.49%** |
| 95% interval for accuracy | 49.20–57.87% | 51.69–59.28% |
| Balanced accuracy | 53.15% | 55.32% |
| Macro-F1 | 52.89% | 55.05% |

The proposed model made **734 more correct predictions**. Accuracy improved for 10 participants, declined for four and tied for one. The observed gain of 1.95 percentage points was statistically inconclusive after correcting for eight comparisons with the baseline (paired Wilcoxon, Holm-adjusted p = 0.198). The two models use the same cohort, so independent validation is still needed.

[Participant results](outputs/proposed/accuracy_subjects.csv) · [Confidence intervals](outputs/proposed/classification_ci.csv) · [Paired tests](outputs/proposed/paired.csv)

## When should the model answer?

Coverage is the fraction of predictions the model accepts. We set a 50% target using only training participants. For the proposed model, we calibrated confidence on individually aligned validation scores and normalized the spread of each participant’s scores using their root mean square (RMS). The table compares the complete prediction rules, so the differences reflect both model tuning and calibration.

| Confidence metric | Baseline | Proposed model with RMS |
|---|---:|---:|
| Coverage with a frozen cutoff | 26.78% | 48.14% |
| Mean absolute distance from the 50% target | 23.22 points | 5.50 points |
| Pooled error among accepted predictions | 31.39% | 32.34% |
| Pooled expected calibration error (lower is better) | 0.1219 | 0.0344 |
| Mean individual calibration error | 0.1494 | 0.1069 |
| Mean error-detection AUROC | 0.635 | 0.666 |

The proposed rule answered more often, with a slightly higher error rate among answers. A separate comparison using the same RMS rule and equal acceptance counts for both classifiers gave 36.50% error for the baseline and 32.74% for the proposed model. This difference was also inconclusive after adjustment (p = 0.106). No rule guarantees a particular error rate for a new person.

![Proposed model calibration and error rate at different levels of coverage](outputs/proposed/candidate_confidence.png)

[Baseline confidence experiments](BASELINE_TRANSFER.md) · [Proposed coverage results](outputs/proposed/candidate_summary.csv) · [Matched comparisons](outputs/proposed/matched_classifier.csv)

## Evaluation and limitations

- Each outer fold holds out one participant across all three sessions. The remaining 14 supply channel selection, scaling, hyperparameter tuning, temperature fitting and the primary acceptance cutoff.
- CORAL and score normalization use a complete unlabeled batch from the new participant. The main experiment is offline. Live prediction on a single window would require a different evaluation.
- The supplied features use temporal smoothing and windows share trial labels. Statistical comparisons use 15 participants. Training sets overlap across folds.
- All 240 electrode selections reproduced from the corresponding source partitions. The 32-channel sets shared about 20 electrodes on average across folds. The channel comparisons did not establish that 32 is optimal or that a fixed headset would perform equally well.
- Additional experiments include ridge classification, shrinkage LDA, a neural network, DANN and a DAN-style method. See the [controlled comparisons](PROPOSED.md) for results and limitations.

## Repository guide

| Study component | Documentation | Tables and figures |
|---|---|---|
| Baseline classifier and channel experiments | [Baseline study](BASELINE.md) | [Baseline outputs](outputs/baseline) |
| Confidence rules on the baseline classifier | [Transfer study](BASELINE_TRANSFER.md) | [Baseline transfer outputs](outputs/baseline_transfer) |
| Proposed classifier, calibration and comparisons | [Proposed study](PROPOSED.md) | [Proposed outputs](outputs/proposed) |

To reproduce the experiments, start with the [setup and run guide](RUN.md). The repository includes [tests](tests), [package versions](requirements.txt) and [input checksums](paper/feature_hashes.json). Use an authorized copy of SEED-IV. The dataset, private checkpoints and window-level predictions are excluded.

The baseline builds on the [team’s nested LOSO implementation](https://github.com/sruthijayesh06/EEG-channel-reduction/commit/583ac5efa71a7107a4a691f179ab241a074e3f26).
