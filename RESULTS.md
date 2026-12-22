# EEG emotion recognition with stable channel selection and uncertainty-aware prediction
## Nested LOSO and reliability under subject shift

**The team protocol achieved 53.54% accuracy** with 32 stability-selected electrodes and jointly tuned C and λ. The paired gain over no alignment was 12.40 percentage points (95% CI 6.46–18.33, Holm-adjusted p = 0.0103). The original 56.34% was exploratory and is superseded.

**The main finding is about coverage under subject shift.** A source-trained rule aiming to answer half the time accepted only 26.78% of test windows. Enforcing a per-participant quota reached 50.02%, with a cost in errors. The quota controls the number of answers. It provides no guarantee of their correctness.

| Primary outcome | Mean across 15 participants | 95% interval |
|---|---:|---:|
| Accuracy | 53.54% | 49.20–57.87% |
| Balanced accuracy | 53.15% | 48.91–57.39% |
| Macro-F1 | 52.89% | 48.65–57.12% |
| Error AUROC, 1 − max probability | 0.635 | 0.601–0.669 |

Each outer fold withheld one participant. The other 14 supplied channel selection, scaling, tuning, temperature calibration and primary thresholds. The three sessions were pooled per person. Unlabeled target features supplied batch moments for alignment. Windows share trial labels and temporal information through LDS smoothing. We use participants for paired inference. All 15 folds and 37,575 windows were evaluated per condition.

![Participant accuracy and coverage](outputs/revision/subject_transfer.png)

[Participant table](outputs/revision/primary_subjects.csv) · [Methods and literature](REVISION_METHODS.md) · [Fold choices](outputs/revision/choices.csv)

## What accounts for the alignment gain?

Every row uses the same four candidate C values, selected on source participants. The last column compares the primary condition with each alternative using exact paired Wilcoxon tests with Holm adjustment across nine contrasts.

| 32-channel condition | Mean accuracy | 95% interval | Adjusted p |
|---|---:|---:|---:|
| Jointly tuned full CORAL | 53.54% | 49.20–57.87% | Reference |
| No adaptation | 41.14% | 36.19–46.08% | 0.0103 |
| Target z-score | 47.79% | 42.15–53.43% | 0.0603 |
| Mean alignment only | 46.51% | 39.78–53.25% | 0.0586 |
| Covariance only, λ = 1 | 39.97% | 34.67–45.27% | 0.0024 |
| Full CORAL, λ = 0 | 44.04% | 41.56–46.53% | 0.00055 |
| Full CORAL, λ = 0.01 | 50.84% | 47.43–54.25% | 0.0586 |
| Full CORAL, λ = 0.1 | 54.19% | 50.25–58.13% | 0.2827 |
| Full CORAL, λ = 1 | 55.36% | 51.71–59.02% | 0.2827 |
| Full CORAL, λ = 10 | 51.08% | 46.24–55.93% | 0.2827 |

Mean alignment and z-scoring each improved on the unadapted average. The joint model's advantage over either simpler control did not reach 0.05 after adjustment. The data do not support attributing the entire gain to covariance alignment. Inner selection chose λ = 0.1 in ten folds and 0.01 in five. Choosing λ = 1 for the headline based on outer accuracy would repeat the model-selection problem.

[Individual scores](outputs/revision/alignment_subjects.csv) · [Intervals](outputs/revision/alignment_ci.csv) · [Paired differences and tests](outputs/revision/alignment_paired.csv)

## Does uncertainty identify mistakes?

Errors accounted for 46.46% of predictions, giving a no-skill precision–recall baseline of 0.465. These metrics pool windows. Participant-mean AUROC above weights within-person rankings equally. Higher AUROC and average precision are better. Lower area under the risk–coverage curve (AURC) is better.

| Score | Error AUROC | Average precision | AURC |
|---|---:|---:|---:|
| 1 − maximum probability | 0.620 | 0.575 | 0.370 |
| Predictive entropy | 0.601 | 0.561 | 0.384 |
| 1 − top-two margin | 0.619 | 0.562 | 0.369 |

Temperature scaling reduced pooled 15-bin ECE from 0.1703 to 0.1219 and negative log likelihood from 1.2064 to 1.1704. Scaling preserved the predicted class. Calibration used aligned source holdouts. These pool several participants while each outer batch has one, so distributions may still differ.

**One trial explains the sharp drop at the right of the calibration plot.** All 30 predictions in the highest occupied post-scaling bin (86.67–93.33% confidence) were wrong. They came from one trial (participant 10, session 1, trial 24). Treat this as one concentrated failure and avoid extrapolating a population error rate from 30 correlated windows.

![Calibration and risk compared with random retention](outputs/revision/uncertainty.png)

[Detection scores](outputs/revision/uncertainty.csv) · [Participant intervals](outputs/revision/uncertainty_ci.csv) · [Calibration](outputs/revision/calibration.csv) · [Reliability bins](outputs/revision/reliability_bins.csv)

## Can a participant quota correct coverage?

| Nominal 50% policy | Actual coverage | Range across people | Pooled error among accepted |
|---|---:|---:|---:|
| Frozen source threshold | 26.78% | 14.13–39.56% | 31.39% |
| Unlabeled batch quota | 50.02% | 50.02–50.02% | 37.14% |
| Random retention in expectation | 50% | — | 46.46% |

The quota retains the 1,253 least uncertain of 2,505 windows per person without labels. Average absolute coverage error fell from 23.22 to 0.02 percentage points by construction. Pooled risk rose by 5.75 points as more predictions were accepted. The mean of 15 paired participant risk increases was 7.90 points (95% interval 3.88–11.93). The two summaries differ because the source rule accepts different counts per participant. The rules operate at different achieved coverages. This comparison cannot establish superior ranking by either rule. Quotas require the whole batch and cannot be used unchanged for streaming.

[Nine coverage levels](outputs/revision/coverage.csv) · [Individual coverage and risk](outputs/revision/coverage_by_subject.csv) · [Paired policy analysis](outputs/revision/policy_paired.csv)

## Earlier independent analysis

| Previous verified analysis | Accuracy | Balanced accuracy | Macro-F1 | Error AUROC |
|---|---:|---:|---:|---:|
| 32 selected electrodes | 54.82% | 54.52% | 54.30% | 0.674 |
| All 62 | 55.73% | 55.43% | 55.51% | 0.685 |

The [previous run](../ML-project/outputs/nested_verified/metrics.csv) used 14 inner holdouts. The team protocol uses grouped three-fold validation and retunes inside source calibration splits. Report all conditions and keep the two protocols separate.

The primary team condition is 32 stability-selected electrodes with jointly tuned C and λ, regardless of which condition performs best. The supplementary channel study fixes C at 0.001 and λ at 1 for every selector. No target labels determine either policy. The per-participant acceptance quota is a separate unlabeled-batch diagnostic.

## Channel selection under matched fixed settings

All 15 outer folds are complete. The 32-channel stability selector had the highest observed mean, but **none of seven accuracy contrasts survived Holm adjustment**. Against ten random headsets the average difference was +1.08 percentage points (paired 95% interval −1.18 to +3.33, raw p = 0.421, adjusted p = 1.000). Against all 62 channels the difference was +0.41 points (−1.77 to +2.59). The results support studying 32 as a compact budget. They do not establish superiority, equivalence or an optimal count.

| Electrode set | Mean accuracy | 95% interval | Adjusted p vs stable 32 |
|---|---:|---:|---:|
| Stable 8 | 50.62% | 46.50–54.75% | 0.289 |
| Stable 16 | 53.38% | 48.87–57.89% | 1.000 |
| Stable 32 | 54.73% | 50.75–58.70% | Reference |
| Stable 48 | 53.65% | 49.05–58.25% | 1.000 |
| All 62 | 54.32% | 50.19–58.44% | 1.000 |
| Random 32, ten-seed mean | 53.65% | 49.85–57.46% | 1.000 |
| Variance 32 | 54.21% | 50.08–58.35% | 1.000 |
| ANOVA 32 | 52.25% | 48.28–56.22% | 1.000 |

![Channel count, participant traces and 95% intervals](outputs/revision/channels.png)

[Participant scores](outputs/revision/channels_subjects.csv) · [Ten random seeds](outputs/revision/random_replicates.csv) · [Intervals](outputs/revision/channels_ci.csv) · [Paired Wilcoxon tests](outputs/revision/channels_paired.csv) · [Methods and published comparisons](REVISION_METHODS.md)

## Scope for the manuscript

Use **EEG Emotion Recognition with Stable Channel Selection and Uncertainty-Aware Prediction: A Nested LOSO Study**. Focus on subject shift and the distinction between controlling coverage and detecting errors. DEAP is excluded. [DANN, DAN, MS-MDA and Gusa](REVISION_METHODS.md#published-cross-subject-seed-iv-context) are published comparisons only. We have not trained those networks here. The results do not establish external generalization or an optimal fixed headset.
