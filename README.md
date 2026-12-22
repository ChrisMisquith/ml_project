# EEG emotion recognition with stable channel selection and uncertainty-aware prediction

[Baseline results](RESULTS.md) · [Run the baseline](RUN.md) · [Methods](REVISION_METHODS.md) · [Follow-up and reproduction guide](TRANSFER.md) · [New results](outputs/transfer/summary.csv)

## What changed in the latest experiment?

**The model answered 48.77% of the time against a 50% target, up from 26.78%, without a quota.** We kept the team's classifier and changed how we estimated confidence. Overall accuracy stayed at **53.54%**. As the model answered more often, the error rate among its answers rose from 31.39% to 36.56%.

| Measure | Team baseline | Align each person separately | Also normalize score spread |
|---|---:|---:|---:|
| Coverage with a cutoff learned from other people | 26.78% | 37.16% | 48.77% |
| Average distance from 50% coverage per person | 23.22 points | 13.72 points | 5.24 points |
| Pooled error among accepted predictions | 31.39% | 34.39% | 36.56% |
| Pooled expected calibration error (lower is better) | 0.1219 | 0.0751 | 0.0366 |
| Mean individual calibration error | 0.1494 | 0.1378 | 0.1200 |
| Negative log likelihood | 1.1704 | 1.1532 | 1.1376 |

**Coverage moved closer to 50% for all 15 people** with separate alignment and root mean square (RMS) normalization (Holm-adjusted paired p = 0.00085). Calibration error fell for 11 of 15 people, but that difference was inconclusive after adjustment. These exploratory results reuse the original cohort and require unlabeled data from the new person.

[Per-person results](outputs/transfer/participants.csv) · [Paired tests](outputs/transfer/paired.csv) · [Calibration and coverage plots](outputs/transfer/transfer.png) · [Original tables](outputs/revision)

## Six review points at a glance

1. **Leakage.** The team fixed the main bug. We verified the fix and completed all 15 folds. Accuracy was **53.54%**.
2. **What helped.** Separate tests showed that alignment helped. The evidence for choosing exactly 32 electrodes was inconclusive.
3. **Statistics.** We added per-person scores, uncertainty intervals and tests that account for multiple comparisons.
4. **Confidence.** The revised rule reached 48.77% coverage using a frozen cutoff. A separate quota reached 50.02% by fixing the number of answers.
5. **DEAP.** We excluded the weak DEAP result. There is no claim that the method works across datasets.
6. **Contribution.** We propose focusing the paper on why confidence rules miss their target for new people and the cost of meeting that target. The manuscript still needs revision.


**The team had already fixed the main leakage bug.** The follow-up work checked that fix, ran the corrected evaluation on SEED-IV, and added comparisons and a way to control how often the model answers for each participant.

**Use 53.54% accuracy (95% interval 49.20–57.87%) for the team’s jointly tuned 32-channel model.** The clearest improvement was over the model without alignment. The evidence for choosing exactly 32 electrodes is weaker. The largest practical issue is that a confidence threshold learned on other people often rejects many more predictions than intended.

This comparison starts from [the team’s correction commit `583ac5e`](https://github.com/sruthijayesh06/EEG-channel-reduction/commit/583ac5efa71a7107a4a691f179ab241a074e3f26). That checkout contained the corrected code and tests, but no completed outputs from the new runner. This note summarizes the subsequent local work and the decisions still needed for the paper.

## 1. Leakage and the headline result

**Already in the team code.** The original script reused the first participant’s channel list for everyone. This let information from a person being tested influence which electrodes were used. The team’s [nested evaluation](https://github.com/sruthijayesh06/EEG-channel-reduction/blob/583ac5efa71a7107a4a691f179ab241a074e3f26/src/evaluate_nested_loso.py#L363) selects channels again inside each training split and keeps the test participant out of model selection and calibration.

**Added in the follow-up.** I ran all 15 leave-one-subject-out (LOSO) folds on 37,575 windows, after checking all 45 feature files against the previous run’s checksums. I added resumable checkpoints and reused each fitted source classifier across target transformations. A regression test compared the optimized calculations with the original team runner. In a separate 360-window check, changing all 24 held-out labels for participant 2 left the selections, calibration, thresholds and predictions unchanged.

**Why several accuracy numbers appear in our files**

| Accuracy | What it measures | How to use it |
|---|---|---|
| 56.34% | Original exploratory result affected by leakage and model selection | Retire it as the headline result |
| 54.82% | Earlier independent nested run with 14 inner holdouts and a different search and calibration procedure | Keep as a separate reference |
| **53.54%** | Team protocol with three grouped inner splits, separate source calibration splits and joint tuning | Primary result |
| 55.36% | Full alignment with λ fixed at 1 and C tuned | Sensitivity analysis only |
| 54.73% | Channel comparison with both C and λ fixed | Compare electrode sets under the same settings |

The 14 training participants determined the electrodes, scaler, classifier penalty C, alignment strength λ, temperature and primary thresholds. At prediction time, correlation alignment (CORAL) used the new participant’s **unlabeled** batch to estimate its mean and covariance. This requires multiple windows in advance. It does not demonstrate single-window streaming.

## 2. Ablations — which components helped?

**Already in the team code.** The team implemented several channel selectors and alignment controls. Its standalone channel comparison used an RBF classifier, while the main analysis used a linear classifier.

**Added in the follow-up.** I ran two controlled studies. The first held the classifier and alignment settings constant while changing electrodes. The second used the same four candidate C values for every alignment method, including no adaptation.

### Electrode comparison

Each row used a linear SVM with C = 0.001 and full CORAL with λ = 1. The random comparison averaged ten seeds within each participant before statistical testing.

| Electrodes | Mean accuracy |
|---|---:|
| Stability-selected 8 | 50.62% |
| Stability-selected 16 | 53.38% |
| **Stability-selected 32** | **54.73%** |
| Stability-selected 48 | 53.65% |
| All 62 | 54.32% |
| Random 32 | 53.65% |
| Highest-variance 32 | 54.21% |
| ANOVA-selected 32 | 52.25% |

The 32-channel selector led the random average by 1.08 percentage points, with a paired 95% interval from −1.18 to +3.33 points. None of the seven accuracy comparisons survived correction for multiple testing. **We can describe 32 as a compact option. We cannot claim it is optimal, superior or equivalent to all 62.**

### Alignment comparison

| Method | Mean accuracy |
|---|---:|
| No adaptation | 41.14% |
| Standardize the target batch | 47.79% |
| Align means only | 46.51% |
| Align covariance only, λ = 1 | 39.97% |
| Full CORAL, jointly tuned | **53.54%** |

The joint model gained **12.40 percentage points** over no adaptation (paired 95% interval +6.46 to +18.33, adjusted p = 0.0103). Its advantage over mean alignment or target standardization alone did not reach the 0.05 threshold after adjustment. We should avoid attributing the whole gain to covariance alignment.

| Fixed λ, with C tuned | 0 | 0.01 | 0.1 | 1 | 10 |
|---|---:|---:|---:|---:|---:|
| Accuracy | 44.04% | 50.84% | 54.19% | 55.36% | 51.08% |

The inner search selected λ = 0.1 in ten folds and 0.01 in five. Choosing λ = 1 after seeing all test results would repeat the original model-selection mistake.

I also added published context for [DANN and DAN](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2024.1464431/full#T6), [MS-MDA](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.778488/full#T2) and [Gusa](https://ieeexplore.ieee.org/abstract/document/10380736). We did not retrain these networks. Their protocols differ, so the papers cannot establish a head-to-head ranking.

## 3. Statistics and reporting

**Already in the team code.** The team implemented participant-level plots, confidence intervals and paired Wilcoxon tests.

**Added in the follow-up.** I generated the participant tables, plots and paired comparisons from the completed runs. I used Holm correction within each family of comparisons to account for testing multiple alternatives.

| Team primary model | Participant mean | 95% interval |
|---|---:|---:|
| Accuracy | 53.54% | 49.20–57.87% |
| Balanced accuracy | 53.15% | 48.91–57.39% |
| Macro-F1 | 52.89% | 48.65–57.12% |

All three sessions were pooled within each participant. Windows from a trial share labels, and the supplied LDS-smoothed features use temporal context. The statistical comparisons therefore use **15 participants**. Treating 37,575 windows as independent would exaggerate precision. The intervals are descriptive because the training sets overlap across folds.

## 4. Uncertainty and selective prediction

**Already in the team code.** The team added uncertainty scores, calibration checks, risk–coverage plots and an alternative threshold based on each source participant’s maximum uncertainty. That threshold asks whether every window from a person can be accepted. The professor’s question concerned the fraction of windows accepted for each person.

**Added in the follow-up.** I kept the source-only rule as the primary policy and added a separate batch quota. The quota ranks each new participant’s windows by uncertainty without seeing labels. To answer half the time it accepts the 1,253 least uncertain windows out of 2,505.

| Policy aiming for 50% coverage | Actual coverage | Range across people | Error among accepted predictions |
|---|---:|---:|---:|
| Frozen source threshold (baseline) | 26.78% | 14.13–39.56% | 31.39% |
| Frozen threshold after separate alignment and RMS normalization | 48.77% | 41.44–59.04% | 36.56% |
| Unlabeled participant quota | 50.02% | 50.02–50.02% | 37.14% |
| Random acceptance, in expectation | 50% | — | 46.46% |

**The quota controls how often the model answers.** It accepted more difficult windows, and the pooled error rate among answers rose by 5.75 percentage points. The two policies operate at different coverage levels. The quota needs the complete batch and does not guarantee a particular error rate.

### What remains uncertain?

At identical 50.02% coverage, the accepted error rate was 37.14% for the baseline and 36.50% with normalization. The difference was inconclusive. When we targeted a 35% error rate on the training participants, the normalized rule exceeded that target for 8 of 15 unseen people.

The main comparison requires all three sessions as one unlabeled batch. An exploratory [one-session version](outputs/transfer/session_check.csv) reached 51.04% coverage on average, ranging from 29.81% to 69.34% across individual sessions. It still requires a complete session.

**Leakage check.** We reused the recorded training-only choices for each fold and reproduced the baseline decisions. Changing the test labels for all 37,575 windows across 15 separate replays left every input to the new policies unchanged. The [audit](src/transfer_audit.py) checks the transfer stage with the original model choices held fixed.

### How well could the baseline spot mistakes?

Incorrect predictions were 46.46% of all windows, so random ranking has an average-precision baseline of about 0.465. Higher AUROC and average precision indicate better detection. Lower area under the risk–coverage curve (AURC) indicates fewer errors across acceptance levels.

| Pooled uncertainty score | Error AUROC | Average precision | AURC |
|---|---:|---:|---:|
| 1 − highest class probability | 0.620 | 0.575 | 0.370 |
| Predictive entropy | 0.601 | 0.561 | 0.384 |
| 1 − gap between the top two probabilities | 0.619 | 0.562 | 0.369 |

Temperature scaling reduced pooled expected calibration error from **0.1703 to 0.1219** and negative log likelihood from 1.2064 to 1.1704. The team’s calibration path used aligned source validation scores. A remaining difference is that source validation batches can contain several people, while the final target batch contains one. All 30 mistakes in the highest occupied confidence bin came from one trial, illustrating why a participant-level analysis matters.

## 5. DEAP

**Team baseline.** The earlier manuscript described a binary classifier that defaulted to the majority class. The team correction commit did not include a revised manuscript.

**Follow-up decision.** I excluded DEAP from this analysis. The next manuscript should remove the old section unless a separate, properly evaluated DEAP study is completed. We make no cross-dataset generalization claim.

## 6. Novelty and positioning

**Team baseline.** The original framing emphasized combining existing techniques and described the system as reliable.

**Proposed revision.** Focus the paper on how individually aligned calibration and score normalization bring coverage closer to the target for unseen people. Report the increase in accepted errors alongside the gain in coverage. The quota provides a separate comparison at a fixed acceptance count.

Suggested title — **EEG Emotion Recognition with Stable Channel Selection and Uncertainty-Aware Prediction: A Nested LOSO Study**

## Handoff for the manuscript

- Use the team protocol’s 53.54% result and its matching methods throughout. Keep the earlier independent run separate.
- Include the channel-count, participant, reliability and risk–coverage plots. Report the inconclusive channel comparisons alongside the alignment gain.
- Keep the batch requirement and the trade-off between coverage and error visible. Remove the old DEAP claims.
- The local follow-up added `src/revision_experiments.py`, `src/revision_analysis.py`, two regression test files, `RESULTS.md`, `REVISION_METHODS.md` and aggregate tables and plots under `outputs/revision/`. See [the run guide](RUN.md) for the tested subset. The manuscript update is still pending.
