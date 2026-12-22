"""Source-only policies and two explicitly unlabeled target adaptations."""
from dataclasses import dataclass

import numpy as np

from src.analyze_uncertainty import uncertainty_from_probabilities
from src.revision_analysis import quota
from src.transfer_scores import SUBJECTS, TEAM

RISK_TARGET = .35
NOMINAL = .5
MEASURES = ('max_probability_uncertainty', 'margin_uncertainty', 'predictive_entropy')


@dataclass
class Decision:
    probabilities: np.ndarray
    temperature: float
    threshold: float
    keep: np.ndarray
    measure: str = 'max_probability_uncertainty'


def normalize(z, ids):
    """Scale each person's centered logits by one positive, label-free RMS."""
    centered = z - z.mean(axis=1, keepdims=True)
    for sid in np.unique(ids):
        mask = ids == sid
        centered[mask] /= max(np.sqrt(np.mean(centered[mask]**2)), 1e-10)
    return centered


def risk_limit(u, wrong, target=RISK_TARGET):
    """Largest source prefix meeting the empirical error target, with ties kept together."""
    order = np.argsort(u, kind='stable')
    sorted_u = u[order]
    ends = np.r_[sorted_u[:-1] != sorted_u[1:], True]
    risk = np.cumsum(wrong[order]) / np.arange(1, len(order)+1)
    valid = sorted_u[ends & (risk <= target)]
    return float(valid[-1]) if len(valid) else -1.0


def calibrate(z, y, ids, unseen):
    cross, _ = TEAM.cross_fit_calibration(z, y, ids, TEAM.GroupSafeTemperatureScalingCalibrator,
                                          n_splits=3)
    cal = TEAM.GroupSafeTemperatureScalingCalibrator().fit(z, y)
    return cross, cal.predict_proba(unseen), cal.temperature_


def decisions(data):
    """No test labels. Outer arrays are ordered by participant and window as in the loader."""
    ids, y, sid = data['ids'], data['y'], int(data['target'])
    oof, outer = data['oof'], data['outer']
    if sid not in SUBJECTS or set(ids) != SUBJECTS - {sid}:
        raise ValueError('Wrong source participants')
    if not np.isfinite(oof).all() or not np.isfinite(outer).all():
        raise ValueError('Non-finite logits')
    if not np.array_equal(outer[0], outer[1]):
        raise ValueError('Baseline and matched methods must share test logits')
    out = {}
    for name, z, unseen in [
        ('baseline', oof[0], outer[0]),
        ('person', oof[1], outer[1]),
        ('person_rms', normalize(oof[1], ids), normalize(outer[1], np.full(len(outer[1]), sid))),
    ]:
        cross, p, temp = calibrate(z, y, ids, unseen)
        u = 1 - p.max(1)
        cuts = TEAM.training_uncertainty_thresholds(cross, [NOMINAL])
        cut = cuts[NOMINAL]
        out[name] = Decision(p, temp, cut, u <= cut)
        # Risk is estimated on cross-fitted source predictions. No formal guarantee.
        limit = risk_limit(1-cross.max(1), cross.argmax(1) != y)
        out[name+'_risk35'] = Decision(p, temp, limit, u <= limit)
        out[name+'_quota'] = Decision(p, temp, np.nan, quota(u, NOMINAL))
        if name == 'person':
            uncertainty = uncertainty_from_probabilities(p)
            for measure in MEASURES[1:]:
                out[measure+'_quota'] = Decision(p, temp, np.nan,
                                                  quota(uncertainty[measure], NOMINAL), measure)

    # Separate protocol. Fit on session-wise aligned scores, then use only
    # session 1 of the new person as a warm-up and score sessions 2 and 3.
    # Each session is aligned independently. No later session informs an earlier one.
    src = np.isin(data['sessions'], [2, 3])
    warm = data['test_sessions'] == 1
    later = np.isin(data['test_sessions'], [2, 3])
    if not warm.any() or not later.any() or not (warm | later).all():
        raise ValueError('Missing warm-up or evaluation sessions')
    cross, p, temp = calibrate(oof[2, src], y[src], ids[src], outer[2])
    source_cut = TEAM.training_uncertainty_thresholds(cross, [NOMINAL])[NOMINAL]
    warm_cut = float(np.median(1-p[warm].max(1)))
    for name, cut in [('session_source', source_cut), ('session_warmup', warm_cut)]:
        out[name] = Decision(p[later], temp, cut, 1-p[later].max(1) <= cut)

    # Exploratory follow-up. Every session, including session 1, is an independent
    # batch. One source cutoff applies to all three. No warm-up or quota.
    groups = ids * 10 + data['sessions']
    for name, z, unseen in [
        ('single_session', oof[2], outer[2]),
        ('single_session_rms', normalize(oof[2], groups),
         normalize(outer[2], data['test_sessions'])),
    ]:
        cross, p, temp = calibrate(z, y, ids, unseen)
        cut = TEAM.training_uncertainty_thresholds(cross, [NOMINAL])[NOMINAL]
        out[name] = Decision(p, temp, cut, 1-p.max(1) <= cut)
    return out
