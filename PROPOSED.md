# Proposed model and controlled comparisons

This follow-up keeps [the original team study](BASELINE.md) and [the earlier transfer study](BASELINE_TRANSFER.md) intact. All experiments use the same 15 participants. Each outer test participant contributes all 2,505 windows in every classification comparison.

**Observed accuracy increased from 53.54% to 55.49%** when each validation participant was aligned individually. Across 37,575 windows the model made 20,850 correct predictions, 734 more than the baseline. Ten people improved, four declined and one tied. The paired difference was +1.95 percentage points (descriptive 95% t interval +0.02 to +3.89). The two-sided Wilcoxon p-value was 0.0494 before and 0.1978 after accounting for the eight comparisons against the baseline. The evidence is insufficient to establish a consistent improvement.

| Method with 32 electrodes | Accuracy | 95% interval |
|---|---:|---:|
| Original nested SVM | 53.54% | 49.20–57.87% |
| Individual validation SVM | **55.49%** | 51.69–59.28% |
| Mean of three source-selected models | 54.90% | 51.08–58.72% |
| DAN-style adaptation | 50.44% | 45.15–55.73% |
| DANN | 31.08% | 27.98–34.17% |
| Plain neural network | 37.96% | 33.67–42.26% |

Balanced accuracy for the individual validation model was 55.32% and macro-F1 was 55.05%. Training folds selected λ = 1 in 13 cases and λ = 0.1 in two. All original baseline predictions were independently reproduced before comparing the changes. The second neural run with per-person standardization produced 49.92%, 37.40% and 47.12% for the DAN-style, DANN and plain neural networks, respectively.

![Accuracy and coverage comparisons](outputs/proposed/comparisons.png)

The left panel includes results with additional per-person input standardization (z). The right panel isolates confidence policies on the original 53.54% classifier.

## 1. Isolation and repeatability

The runner verifies the hashes of all 45 feature files and checks the subject IDs and split order against the nested training records. We regenerated all **240 selections** from source features, labels and participant IDs alone. Every 32-electrode list matched exactly. Each outer fold has one final training stage and three calibration stages. Each stage makes one selection on its fit set and three on its inner training partitions. The [audit table](outputs/proposed/selection_audit.csv) records each check. Replaying these selections also guards against stale or incorrectly indexed checkpoints.

The source scaler, tuning and electrode selection exclude the outer participant. CORAL, per-person standardization, score normalization and adaptation may use that person's complete unlabeled feature batch. These experiments concern offline adaptation. They still require validation on new participants. Repeated development on this cohort means the new comparisons are exploratory.

## 2. Classification controls

**Same 32-channel SVM.** The baseline aligns the participants in each inner validation group together. The first alternative aligns each validation participant separately, matching the single-person outer task. We evaluate all four C values and five CORAL settings from the original grid. We rank configurations by mean accuracy across the 14 validation participants, breaking ties by grid order. The second alternative averages the three highest-ranked models after centering each window's four scores and dividing by each model's unlabeled batch RMS. We fixed the three-model rule before seeing these results. Neither method discards difficult windows. This experiment concerns classification only. We separately recalibrated the individual validation SVM in Section 4.

**Neural controls.** We used the same fold-specific features and inner training partitions. A plain multilayer perceptron (MLP) provides the neural control. The [DANN approach](https://arxiv.org/abs/1505.07818) trains a domain discriminator with a reversed gradient. A [DAN-style control](https://proceedings.mlr.press/v37/long15.html) aligns hidden representations with a linear-time discrepancy estimate using three Gaussian kernels. Our simplified network uses one adapted layer and fixed equal kernel weights. It is a local implementation, not a reproduction of a published benchmark.

- All three networks use 128 and 64 ReLU hidden units, four outputs, AdamW at 0.001 with weight decay 0.001, and batches of 512 source examples. The two adaptation methods also use 512 unlabeled target examples. The adversarial branch has 32 hidden units. Adaptation strength increases from zero toward one using a tanh schedule. Networks share matched initial draws and sample streams but have independent weights.
- For each method we choose 100 or 300 steps on three source validation splits averaged over seeds 31, 73 and 101. No target label selects a checkpoint, model or seed. The inner adaptation batch pools validation participants as in the team tuning procedure. The outer batch contains one person.
- The first run uses source scaling. After observing weak DANN results we ran a separate exploratory comparison with additional per-person feature standardization (suffix z). This uses the unlabeled target batch even for the MLP. Both sets of results are kept. MS-MDA and GUSA remain literature comparisons.
- [First run by seed](outputs/proposed/neural_seeds.csv) · [Per-person standardization by seed](outputs/proposed/neural_person_seeds.csv) · [Training-only SVM grid](outputs/proposed/accuracy_grid.csv)

### Do the same electrodes come back?

| Selector | Average shared electrodes out of 32 | Mean intersection divided by union |
|---|---:|---:|
| Team stability selector | 20.09 | 0.461 |
| Variance | 28.63 | 0.823 |
| ANOVA | 30.28 | 0.904 |

Only FPZ, F4 and FT7 appeared in every team selection. Independently drawn random sets would share 16.52 electrodes on average. The training sets share 13 people between folds, so the 105 pair comparisons are descriptive. Similarity between selections does not establish higher accuracy. No across-fold consensus was fed back into the classifiers.

[Selection frequencies](outputs/proposed/channel_frequency.csv) · [Pairwise overlap](outputs/proposed/channel_pairs.csv)

### Can choosing a different linear model improve accuracy?

After the first accuracy study, we compared two more classifiers using the same individual validation procedure. Each family had 20 combinations of regularization and CORAL strength. Ridge penalties were 0.0001, 0.01, 0.1 and 1 times the number of training windows. LDA used covariance shrinkage of 0.01, 0.1, 0.5 and 0.9. A separate rule selected the best of the three families on the inner validation participants, with ties favoring the SVM then ridge.

| Classifier | All-window accuracy | 95% interval |
|---|---:|---:|
| SVM with individual validation | 55.49% | 51.69–59.28% |
| Shrinkage LDA | 54.48% | 50.48–58.47% |
| Ridge | 54.04% | 50.57–57.51% |
| Family chosen on training folds | 53.19% | 49.91–56.47% |

Training folds chose ridge 10 times, SVM three times and LDA twice. Expanding the search did not improve the observed result. We retained this comparison separately and adjusted its six paired tests as one family. None of the additional approaches clearly improved on the original baseline.

[Scores by person](outputs/proposed/linear_subjects.csv) · [Inner scores](outputs/proposed/linear_grid.csv) · [Paired tests](outputs/proposed/linear_paired.csv)

## 3. Statistics

We average seed scores within each person before inference. The unit of analysis is one participant. The tables include two-sided paired exact Wilcoxon tests and descriptive 95% paired t intervals. Holm adjustment is applied separately across eight comparisons against the original classifier, four matched neural comparisons and twenty confidence comparisons. The training folds overlap, and the smoothed windows within each trial are correlated.

[Per-person classification](outputs/proposed/classification_subjects.csv) · [Classification intervals](outputs/proposed/classification_ci.csv) · [Paired differences and tests](outputs/proposed/paired.csv)

## 4. Which change helps coverage on the original 53.54% classifier?

We retained the original classifier and isolated two changes to the calibration scores. The RMS-only arm keeps the original pooled alignment for source holdouts, then normalizes each person's scores separately. All temperatures and acceptance cutoffs are learned from source holdouts. The separate standardized uncertainty rule takes one minus the highest calibrated probability after individual alignment and converts it to a z-score within each person's unlabeled batch. Entropy and top-two margin use the same individual calibration without RMS.

| Rule aiming to answer half the time | Actual coverage | Mean absolute miss per person | Mean individual calibration error | Pooled error among answers |
|---|---:|---:|---:|---:|
| Original | 26.78% | 23.22 points | 0.1494 | 31.39% |
| Individual alignment | 37.16% | 13.72 points | 0.1378 | 34.39% |
| RMS alone | 48.98% | 5.52 points | 0.1164 | 36.51% |
| Individual alignment + RMS | 48.77% | 5.24 points | 0.1200 | 36.56% |
| Standardized uncertainty | 49.01% | 2.21 points | 0.1378 | 37.08% |
| Margin | 39.11% | 11.99 points | 0.1378 | 34.37% |
| Entropy | 35.59% | 15.23 points | 0.1378 | 35.33% |

Standardizing uncertainty had the smallest average miss at all five tested levels (20%, 30%, 50%, 70%, 90%). This is a frozen cutoff applied to scores rescaled within each new batch. The transformation uses the entire batch and preserves the order within a person. It changes the acceptance rate but cannot improve that ordering. At equal 50% quotas, individual alignment plus RMS had 36.50% error and standardized uncertainty had 36.92%. No rule guarantees a person's error rate. Calibration error in this table is averaged across people, unlike the pooled error of 0.0366 for the combined method in the previous report.

[All five coverage targets](outputs/proposed/threshold_summary.csv) · [Individual outcomes](outputs/proposed/threshold_participants.csv)

### Recalibration of the 55.49% proposed model

We then reran all 45 source calibration fits for the individual validation SVM. Each of the three holdouts within an outer fold gets its own 20-configuration search using only the remaining source participants. The held-out source scores feed temperature fitting and the cross-fitted cutoffs. We kept test labels separate until all rules were frozen. This is a separate analysis from the 53.54% table above.

| 50% target on the new SVM | Coverage | Mean absolute miss per person | Pooled error among answers | Mean error AUROC |
|---|---:|---:|---:|---:|
| Individual alignment and temperature | 39.02% | 13.06 points | 30.87% | 0.665 |
| With RMS normalization | 48.14% | 5.50 points | 32.34% | 0.666 |
| With standardized uncertainty instead | 48.26% | 2.98 points | 32.75% | 0.665 |
| Margin | 41.75% | 10.06 points | 31.14% | 0.658 |
| Entropy | 37.82% | 16.14 points | 32.15% | 0.654 |

Standardized uncertainty brought coverage closer to 50% for 14 of 15 people compared with temperature alone (adjusted p = 0.00146). It does not ensure a desired error rate. RMS reduced pooled calibration error from 0.1822 before calibration to 0.0344 with temperature scaling. Temperature scaling alone reached 0.0639. Mean individual calibration error with RMS was still 0.1069.

At the same quota of 1,253 answers per participant with RMS, the original and new SVMs had 36.50% and 32.74% error respectively. That difference remained inconclusive after adjustment (p = 0.106). The [confusion matrix](outputs/proposed/candidate_confusion.csv) also shows a weakness on fear, where only 3,652 of 9,225 windows were correctly identified.

![Calibration and risk for the individual validation SVM](outputs/proposed/candidate_confidence.png)

The [eight policy comparisons](outputs/proposed/candidate_paired.csv) and [nine comparisons between classifiers using matched rules](outputs/proposed/matched_classifier.csv) use separate Holm adjustments. Within-person ranks for standardized uncertainty are identical to the maximum probability rule. The risk plot therefore shows only one of those curves. We report per-person average precision alongside the prevalence of errors in the participant table.

[Source searches](outputs/proposed/recalibration_grid.csv) · [Five coverage targets](outputs/proposed/candidate_summary.csv) · [Participant table](outputs/proposed/candidate_participants.csv) · [Intervals](outputs/proposed/candidate_intervals.csv) · [Pooled calibration](outputs/proposed/candidate_calibration.csv)

## Reproduction

Start with the [baseline setup](RUN.md) and the [transfer replay](BASELINE_TRANSFER.md). Keep all private inputs in their original layout. Use Python 3.13 from the project environment. For the GPU run we used PyTorch 2.11.0+cu128 on an RTX 4060 laptop. Only the neural comparison and its corresponding test need PyTorch. Run these commands after the baseline and transfer steps. The following PowerShell commands assume an active environment and a local SEED_IV folder. For an external dataset, add --data followed by the dataset directory to the channel, neural and accuracy commands.

```powershell
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$base = "scratch/revision/CACHE_KEY"
python -m src.review_channels $base --workers 6
python -m src.review_neural $base --smoke
python -m src.review_neural $base
python -m src.review_neural $base --per-person
python -m src.review_accuracy $base --workers 6
python -m src.review_thresholds --workers 3
python -m src.review_report
python -m src.review_linear $base --workers 4
python -m src.review_recalibrate $base --workers 6
python -m src.review_confidence
python -m pytest -q tests/test_review_controls.py
```

Replace CACHE_KEY with the directory printed by the original revision runner. Add --device cpu for a CPU neural run. Numerical results can vary across hardware and library versions. All outputs go to outputs/proposed. No EEG features or individual window predictions are included.
