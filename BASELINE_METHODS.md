# Baseline methods and published comparisons

## Study design

The primary endpoint is four-class window accuracy for **32 stability-selected electrodes with jointly tuned LinearSVC C and CORAL λ**. We keep this choice even if a comparison scores higher. Earlier exploratory analyses on this same cohort informed the design. There is no independent external cohort.

The 45 input feature files must match the original SEED-IV hashes. Each participant supplies 2,505 four-second windows across sessions (851, 832, 822). All three sessions are pooled in every partition. The 15 outer folds each hold out every trial from one participant. Labels are shared within trials, and the supplied de_LDS features use temporal smoothing. The 37,575 windows are correlated. Participants are the units for paired comparisons.

**What is nested.** In each outer fold, three grouped validation splits use only the 14 source subjects. A fresh stability ranking uses three further grouped splits in each fit partition. Each physical channel contributes all five frequency bands. We fit StandardScaler and LinearSVC on that partition. We select the highest mean of three validation accuracies (one vote per split, as in the team runner). Ties favor the first grid entry. C takes 0.0005, 0.001, 0.005 and 0.01 in every condition. Full CORAL searches λ in 0, 0.01, 0.1, 1 and 10. We also show each λ separately with C tuned. At λ=0 the symmetric eigendecomposition retains a numerical floor of 1e−8.

**What the target contributes.** Unlabeled validation or test features are transformed after source standardization. With no adaptation the frozen source classifier sees the scaled batch directly. Target z-scoring centers and scales each feature by target statistics. Mean alignment translates the target to the source mean. Covariance-only CORAL whitens and recolors the centered batch, then restores its target mean. Full CORAL restores the source mean instead. Compare covariance-only and full CORAL at the same λ of 1 to isolate centering. The primary condition uses all unlabeled sessions of one test subject together. Inner validation pools the participants in each validation batch. This difference in batch composition can affect calibration transfer. Only the unadapted classifier can be used unchanged without a target batch.

**Calibration.** For each of three additional source-group holdouts, the procedure retunes C and λ and selects electrodes using just the remaining source subjects. The calibration logits use the corresponding alignment, including CORAL for the primary model. Cross-fitted temperatures produce source probabilities for acceptance cutoffs. A final temperature minimizes negative log likelihood on the source out-of-fold logits. The resulting temperature and cutoffs are frozen for target scoring. Source calibration models use fewer subjects than the final fit. The source score distribution can still differ from the target distribution.

**Efficiency.** Each distinct source SVM is fit once per C and partition because the target-to-source transformation leaves its inputs unchanged. The team selector, split rules, alignment, calibration and threshold helpers are reused. The [regression test](tests/test_revision_experiments.py) checks all transformation scores against the original function and compares the joint model's predictions with the original runner under a held-out label perturbation on a synthetic fixture. No fixture supplies reported study metrics.

## Secondary channel study

All selectors use the same fixed LinearSVC C=0.001 and full CORAL λ=1 to isolate channel effects. This historical setting is a controlled sensitivity analysis. It does not select the primary model. Each outer source set supplies one stability ranking, truncated at 8, 16, 32 or 48 electrodes. All 62 are the reference. At 32 we additionally rank by mean band variance and mean ANOVA F across the five bands. Each of ten fixed random seeds (4200–4209) specifies one headset for all folds. Average the ten scores within each participant before inference. A comparison under these fixed settings does not establish an optimal budget under independent retuning.

## Statistical and selective analysis

- Means and two-sided 95% Student t intervals use 15 participant metrics (14 degrees of freedom). Paired intervals use participant differences. Two-sided exact Wilcoxon signed-rank tests omit zero differences and average tied ranks. Holm adjustment is separate per metric within the nine alignment contrasts and the seven channel contrasts. These are exploratory comparisons because the training sets overlap. A nonsignificant result cannot establish equivalence.
- Error is the positive class. Average precision summarizes the precision–recall curve relative to error prevalence. Uncertainty scores are one minus maximum probability, entropy in nats and one minus the top-two probability gap. AURC integrates cumulative error against coverage by the trapezoid rule with a zero origin. Lower AURC is better. The expected random-retention risk is the full error fraction at every nonzero coverage.
- Reliability uses 15 equal-width top-confidence bins. ECE weights the absolute accuracy–confidence gap by bin frequency. We also report negative log likelihood before and after temperature scaling. These are outer-test diagnostics.
- **Frozen source thresholds** are primary. Their coverage is measured on new subjects. A separate **target batch quota** takes the lowest-uncertainty windows for each subject, with the count rounded to the nearest integer (half up) and ties resolved in original order. It uses no target labels, but requires an entire unlabeled batch. This enforces an acceptance count, not an error guarantee. Neither model selection nor calibration uses this diagnostic. Post-hoc risk curves also require the full ranking.
- DEAP is excluded. No binary transfer claim is made.

## Published cross-subject SEED-IV context

These values come from the cited comparisons. We did not retrain the deep methods. Session pooling, input processing, channel counts and model selection differ. No paired test or superiority claim across papers is justified.

| Method | Reported accuracy | Source |
|---|---:|---|
| DANN | 47.66% | [SH-MDA, Table 6](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2024.1464431/full#T6) |
| DAN | 48.39% | [SH-MDA, Table 6](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2024.1464431/full#T6) |
| MS-MDA | 59.34% | [Chen et al., Table 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.778488/full#T2) |
| Gusa | 75.12% | [Secondary comparison, Table 2, average column](https://escholarship.org/content/qt758504hj/qt758504hj_noSplash_3448553a01838d04032b8411b369000d.pdf#page=6), [original method](https://ieeexplore.ieee.org/abstract/document/10380736) |

For example, [Chen et al., Table 2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.778488/full#T2) reports 32.44% for DAN, quite different from the other table. This illustrates why the within-cohort controls carry more weight.

## Reproduction

See the [standalone run guide](RUN.md) and [results](BASELINE.md).
