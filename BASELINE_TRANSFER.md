# Baseline confidence experiments (53.54% classifier)

See [the proposed model](PROPOSED.md) for the separate 55.49% experiment.

How well do confidence and acceptance thresholds transfer to a new person?

**We got closer to the desired coverage for all 15 people.** A cutoff learned from other participants accepted 48.77% of predictions on average, against a target of 50%. The team baseline accepted 26.78%. Overall classification accuracy stayed at 53.54%. More answers came with more errors.

[Original results](BASELINE.md) · [Summary](outputs/baseline_transfer/summary.csv) · [Each participant](outputs/baseline_transfer/participants.csv) · [Paired tests](outputs/baseline_transfer/paired.csv) · [Calibration bins](outputs/baseline_transfer/reliability.csv)

## 1. Confidence calibration

The team already applied CORAL to the calibration scores. The remaining difference was that calibration aligned several people together while testing aligned one person at a time. We kept the team’s source models and changed how each validation participant was transformed. The third row also adjusts for how widely a person’s scores vary.

| Method | Pooled calibration error | Mean individual calibration error | Negative log likelihood | Mean error AUROC |
|---|---:|---:|---:|---:|
| Team baseline | 0.1219 | 0.1494 | 1.1704 | 0.635 |
| Align each person separately | 0.0751 | 0.1378 | 1.1532 | 0.636 |
| Separate alignment and RMS normalization | 0.0366 | 0.1200 | 1.1376 | 0.637 |

Lower calibration error (15 equal-width confidence bins) and negative log likelihood are better. Higher AUROC means better ranking of errors. Pooling can hide overconfidence in one person and underconfidence in another. Individual calibration error fell for 11 of 15 participants with normalization. The paired differences in calibration error and negative log likelihood were inconclusive after correcting for multiple comparisons. Error ranking changed little.

## 2. Can we answer half the time without a quota?

| Frozen rule learned from 14 source participants | Coverage | Range by person | Mean absolute distance from 50% | Pooled error among answers |
|---|---:|---:|---:|---:|
| Team baseline | 26.78% | 14.13–39.56% | 23.22 points | 31.39% |
| Separate alignment | 37.16% | 21.88–53.45% | 13.72 points | 34.39% |
| Separate alignment and RMS normalization | 48.77% | 41.44–59.04% | 5.24 points | 36.56% |

These rules use a source cutoff with no required acceptance count. Normalization reduced the mean absolute coverage gap by 17.99 percentage points (paired 95% t interval 13.42–22.55, Holm-adjusted Wilcoxon p = 0.00085). All three use an unlabeled batch containing the new participant’s three sessions. They cannot make a real-time decision on an isolated window.

![Calibration and percentage of windows accepted per participant](outputs/baseline_transfer/transfer.png)

The dashed horizontal lines mark the 50% goal. Larger calibration dots represent more windows. The right panel uses a separate protocol described below.

### Equal coverage and an error target

- **Equal coverage.** Keeping exactly 1,253 of 2,505 windows per person yielded 37.14% pooled error for the baseline and 36.50% with separate alignment and normalization. The paired difference was inconclusive (adjusted p = 0.568). With separate alignment alone, maximum probability, top-two margin and entropy yielded 36.92%, 37.38% and 38.44% respectively.
- **Same source error target.** For each method we took the largest set of most confident cross-fitted source predictions with empirical error at most 35%, keeping ties together. The baseline answered 9.35% of windows with 33.51% pooled error and abstained completely for two people. Separate alignment yielded 32.46% coverage and 35.12% error. Adding normalization yielded 48.45% coverage and 37.75% error. Eight of 15 people exceeded 35% error with that last policy. This is an empirical heuristic with no conformal or individual risk guarantee. The achieved error rates differ, so these are not equal-risk results.

### Operating with less target data

**First-session warm-up.** We aligned each session separately. We used a temperature learned from source holdouts for sessions 2 and 3. For the new participant we used the median uncertainty of session 1 as a cutoff for both later sessions. The cutoff stayed frozen. On sessions 2 and 3 the corresponding source cutoff reached 41.75% coverage with 33.97% pooled error. Warm-up reached 49.89% with 35.67% error. Its coverage ranged from 34.22% to 63.66% across people. The reduction in individual coverage gap was inconclusive (adjusted p = 0.753).

**One session at a time.** After observing the full-batch results, we explored applying CORAL and normalization independently to each complete session with no warm-up. Using source cutoffs, coverage moved from 40.69% to 51.04% and pooled error from 32.72% to 34.40%. Classification accuracy was 53.20% in both cases. Across the 45 individual sessions, coverage after normalization ranged from 29.81% to 69.34%. These [session results](outputs/baseline_transfer/session_check.csv) are descriptive and excluded from the primary paired comparisons. Each session must finish before scoring. No later session contributes to an earlier one.

## How the experiment was protected

- The [team baseline](BASELINE_METHODS.md) stays in `outputs/baseline`. We verified the 45 input hashes, the 15 outer partitions and the recorded source splits. We reused the team’s recorded electrode, C and λ choices for each split. The original classifier tuning procedure remains unchanged.
- Each outer participant had three source calibration fits and one final source fit. Each calibration model excluded its entire held-out source group. We aligned each member of that group individually with the same fitted source model. This preserves the team’s three grouped splits. It does not retrain 14 separate inner models. The difference in training set size between calibration and final fitting remains.
- For RMS normalization we subtract the four-class mean from each window’s scores, then divide all centered scores in the batch by their root mean square, floored at 1e-10. This positive rescaling preserves the predicted class. Batch statistics use features and scores without labels. The effective scale depends on the new participant.
- Temperatures are fitted on out-of-fold source scores. Source confidence cutoffs use temperatures cross-fitted by source participant and the median of one minus maximum probability. The final temperature uses all 14 participants’ out-of-fold scores. The two explicit exceptions to frozen source cutoffs are the quota and warm-up comparisons.
- Before comparing policies we checked the replayed raw scores, fitted baseline temperatures, thresholds and baseline decisions against the saved run. Changing all held-out labels in turn left the complete inputs to the transfer policies identical in all 15 replays. This check replays the transfer stage with saved choices. It does not rerun the original hyperparameter search.
- All 15 folds were scored before reading the evaluation label file. Paired tests use participants as units, with Holm adjustment across 14 complete contrasts. We omit paired risk tests where an entire participant has no accepted answers. Pooled risk weights each accepted window equally. Mean risk weights each participant with answers equally.
- The follow-up was motivated by prior results on this cohort. Training folds overlap and LDS-smoothed windows share temporal information. Treat intervals and tests as exploratory. Independent validation is still needed before claiming generalization.

## Reproduce locally

Follow [the setup and baseline run](RUN.md) first. From the repository root, replace CACHE_KEY with the baseline directory printed by the team revision runner. For an externally stored dataset append `--data "path/to/SEED_IV"` to the scores and audit commands. No personal source checkout is required.

```sh
python -m src.transfer_scores scratch/revision/CACHE_KEY --workers 5 --smoke
python -m src.transfer_scores scratch/revision/CACHE_KEY --workers 5
python -m src.transfer_audit scratch/revision/CACHE_KEY --workers 5
python -m src.transfer_analysis
python -m pytest -q tests/test_transfer.py
```

The CPU runner uses the original scikit-learn solver and limits each worker to one numerical thread. The smoke test runs one fold. The full replay refits 60 source classifiers. The audit repeats those fits with perturbed test labels. Private scores and labels stay under ignored `scratch/transfer`. The final analysis writes aggregate files to `outputs/baseline_transfer`. Keep the original study and these follow-up results separate.
