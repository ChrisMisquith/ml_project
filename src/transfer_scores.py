"""Reconstruct team fits from nested source choices, then vary only alignment batches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from src import revision_experiments as rev
from src.revision_analysis import validate

TEAM = rev.team
SUBJECTS = set(range(1, 16))
SESSIONS = (1, 2, 3)


def check_stage(stage, fit_ids, scored_ids):
    fit = set(np.unique(fit_ids))
    scored = set(np.unique(scored_ids))
    if fit & scored or fit != set(stage['sources']) or scored != set(stage.get('scored', scored)):
        raise ValueError('Subject overlap or wrong source checkpoint')
    channels = stage['channels']
    if len(set(channels)) != 32 or not set(channels) <= set(range(62)):
        raise ValueError('Invalid channel selection')


def replay(x, y, batch, people, sessions, stage, seed):
    """One source fit. Align the held-out features by group, person or person-session."""
    cols = TEAM._physical_feature_builder(stage['channels'])
    c, mode, lam = stage['winners']['joint']
    if mode != 'coral' or c not in rev.CS or lam not in rev.LAMS:
        raise ValueError('Invalid joint selection')
    scaler = rev.StandardScaler().fit(x[:, cols])
    source = scaler.transform(x[:, cols])
    classifier = rev.LinearSVC(C=c, dual=False, random_state=seed, max_iter=2000,
                               tol=1e-2).fit(source, y)

    def aligned(idx):
        target = scaler.transform(batch[idx][:, cols])
        return classifier.decision_function(TEAM.align_target_features(source, target, mode, lam))

    pooled = aligned(slice(None))
    person = np.empty_like(pooled)
    session = np.empty_like(pooled)
    for sid in np.unique(people):
        one = people == sid
        person[one] = pooled if one.all() else aligned(one)
        for number in np.unique(sessions[one]):
            subset = one & (sessions == number)
            session[subset] = aligned(subset)
    return pooled, person, session


def reconstruct(x, y, ids, sessions, target_x, target_sessions, target, audit):
    """Only source labels enter this function. Target scores never enter source refits."""
    if set(ids) != SUBJECTS - {target} or len(y) != len(ids):
        raise ValueError('Outer source mismatch')
    validate(audit, target)
    oof = np.full((3, len(y), 4), np.nan)
    for i, (tr, va) in enumerate(rev.grouped_splits(ids, 3), 1):
        stage = audit[f'calibration_{i}']
        check_stage(stage, ids[tr], ids[va])
        oof[:, va, :] = replay(x[tr], y[tr], x[va], ids[va], sessions[va],
                                stage, 42 + target * 100 + i)
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete source holdouts')
    target_ids = np.full(len(target_x), target)
    check_stage(audit['outer'], ids, target_ids)
    outer = replay(x, y, target_x, target_ids, target_sessions, audit['outer'], 42 + target)
    return oof, np.stack(outer)


def fold(x, y, ids, sessions, target, cache, dest):
    audit = json.loads((cache / f'nested_{target}.json').read_text())
    source = ids != target
    oof, outer = reconstruct(x[source], y[source], ids[source], sessions[source],
                             x[~source], sessions[~source], target, audit)
    # Fail closed on a stale or incompatible checkpoint. No fitting uses test outcomes.
    ref = pd.read_csv(cache / f'nested_{target}.csv',
                      usecols=['condition', 'subject_id', 'z0', 'z1', 'z2', 'z3', 'accept_50'])
    ref = ref[ref.condition == 'joint']
    if set(ref.subject_id) != {target}:
        raise ValueError('Mismatched baseline predictions')
    np.testing.assert_allclose(outer[0], ref[['z0','z1','z2','z3']], atol=1e-9, rtol=1e-9)
    cal = TEAM.GroupSafeTemperatureScalingCalibrator().fit(oof[0], y[source])
    cross, _ = TEAM.cross_fit_calibration(oof[0], y[source], ids[source],
                                          TEAM.GroupSafeTemperatureScalingCalibrator, n_splits=3)
    cut = TEAM.training_uncertainty_thresholds(cross, [.5])[.5]
    old = audit['policies']['joint']
    np.testing.assert_allclose([cal.temperature_, cut],
                               [old['temperature'], old['thresholds']['0.5']], atol=1e-6)
    np.testing.assert_array_equal(1-cal.predict_proba(outer[0]).max(1) <= cut, ref.accept_50)
    tmp = dest / f'{target}.tmp.npz'
    np.savez(tmp, oof=oof, outer=outer, ids=ids[source], sessions=sessions[source],
             y=y[source], test_sessions=sessions[~source], target=target)
    tmp.replace(dest / f'{target}.npz')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('--data', type=Path, default=Path('SEED_IV'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    manifest = json.loads(Path('paper/feature_hashes.json').read_text())
    actual = {p.relative_to(args.data).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (args.data / 'eeg_feature_smooth').glob('*/*.mat')}
    if actual != manifest or len(actual) != 45:
        raise ValueError('Feature hashes differ')
    d = TEAM.load_seed_iv_dataset(data_dir_override=args.data)
    m = d.metadata
    if d.X.shape != (37575,310) or m.duplicated(rev.KEYS).any() or set(m.subject_id) != SUBJECTS:
        raise ValueError('Unexpected SEED-IV layout')
    np.testing.assert_array_equal(m.groupby(['subject_id','session_id']).size().unstack(),
                                  np.tile([851,832,822], (15,1)))
    np.testing.assert_array_equal(m.label, d.y)
    dest = Path('scratch/transfer') / ('smoke' if args.smoke else 'full')
    dest.mkdir(exist_ok=True, parents=True)
    (dest / 'complete.json').unlink(missing_ok=True)
    targets = [1] if args.smoke else sorted(SUBJECTS)
    with parallel_config(backend='loky', inner_max_num_threads=1, temp_folder=str(dest)):
        done = Parallel(n_jobs=1 if args.smoke else args.workers, verbose=10)(
            delayed(fold)(d.X, d.y, m.subject_id.to_numpy(), m.session_id.to_numpy(),
                          t, args.baseline, dest) for t in targets)
    # Keep evaluation labels separate from scores until all folds are complete.
    if not args.smoke:
        np.savez(dest / 'truth.npz', ids=m.subject_id.to_numpy(), y=d.y,
                 sessions=m.session_id.to_numpy())
        (dest / 'complete.json').write_text(json.dumps(done))
    print(dest)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
