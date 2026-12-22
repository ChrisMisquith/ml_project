# Reproduce the SEED-IV study

Run commands from the repository root. The tested environment used Python 3.13.1 on Windows. Use a fresh environment with the recorded package versions.

```powershell
git clone https://github.com/ChrisMisquith/ml_project.git
cd ml_project
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, create the environment with `python3.13 -m venv .venv` and activate it with `source .venv/bin/activate`.

## Check the code without EEG data

```sh
python -m pytest -q tests/test_revision_analysis.py tests/test_revision_experiments.py tests/test_nested_loso.py tests/test_nested_loso_integration.py tests/test_coral_statistics.py tests/test_uncertainty_analysis.py
```

These 49 tests cover the runner, analysis and supporting methods. Other team tests include historical experiments that require local data or earlier output files. The primary results come from the two revision modules below. Earlier experiments in src are included for reference.

## Fit all folds

Use an authorized SEED-IV copy. Put the following files under the repository root or use `--project` to point to the parent directory of SEED_IV.

```text
SEED_IV/
  Channel Order.xlsx
  eeg_feature_smooth/
    1/    (15 participant .mat files)
    2/    (15 participant .mat files)
    3/    (15 participant .mat files)
```

The loader also accepts channel_62_pos.locs for electrode order. The runner checks all 45 feature files against [the checksum manifest](paper/feature_hashes.json). If they differ, verify the directory layout and feature release before continuing.

```sh
python -m src.revision_experiments --workers 5
```

This CPU run prints a folder under scratch/revision. Reduce workers if memory is limited. Repeating the same command resumes completed folds with matching inputs and code. Keep scratch private. It contains predictions for individual windows.

## Regenerate the results

After both experiments finish for all 15 participants, replace CACHE_KEY with the folder name printed above.

```sh
python -m src.revision_analysis scratch/revision/CACHE_KEY
```

This rewrites 17 CSV tables and three PNG figures in [outputs/baseline](outputs/baseline). Check the mean accuracy in primary_subjects.csv against 53.54%. See [results](BASELINE.md) for interpretation.

## Reproduce the proposed model

Next run the [baseline confidence experiments](BASELINE_TRANSFER.md#reproduce-locally), followed by the [proposed model and comparisons](PROPOSED.md#reproduction). Use the same baseline cache for both. The SVM and confidence analyses run on CPU. Only the neural comparisons require PyTorch.
