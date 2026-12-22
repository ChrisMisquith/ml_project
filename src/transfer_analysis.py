"""Evaluate locked decisions. Save only participant aggregates and paired comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from src.analyze_uncertainty import (
    expected_calibration_error, reliability_bins, uncertainty_from_probabilities,
)
from src.revision_analysis import interval, holm_adjust, exact_wilcoxon_signed_rank
from src.transfer import decisions, NOMINAL, RISK_TARGET, SUBJECTS

DEST = Path('outputs/baseline_transfer')
PRIMARY = ('baseline', 'person', 'person_rms')


def evaluate(name, sid, decision, y):
    p = decision.probabilities
    keep = decision.keep
    err = p.argmax(1) != y
    gap = abs(keep.mean()-NOMINAL)
    return dict(subject=sid, policy=name, windows=len(y), accuracy=1-err.mean(),
                temperature=decision.temperature, threshold=decision.threshold,
                ece=expected_calibration_error(p, y), nll=log_loss(y,p),
                auroc=roc_auc_score(err, uncertainty_from_probabilities(p)[decision.measure]),
                accepted=int(keep.sum()),
                errors=int(err[keep].sum()), coverage=keep.mean(), absolute_gap=gap,
                risk=err[keep].mean() if keep.any() else np.nan)


def compare(frame):
    rows = []
    for ref, names, metrics in [
        ('baseline', ['person','person_rms'], ['ece','nll','absolute_gap']),
        ('session_source', ['session_warmup'], ['absolute_gap','risk']),
        ('baseline_quota', ['person_quota','person_rms_quota','margin_uncertainty_quota',
                            'predictive_entropy_quota'], ['risk']),
        ('baseline_risk35', ['person_risk35','person_rms_risk35'], ['coverage','risk']),
    ]:
        for metric in metrics:
            w = frame.pivot(index='subject',columns='policy',values=metric)
            for name in names:
                diff = (w[name]-w[ref]).round(12)
                if diff.isna().any():
                    continue  # A policy may abstain entirely. Never impute a zero error rate.
                _,p = exact_wilcoxon_signed_rank(diff)
                rows.append(dict(reference=ref, method=name, metric=metric, p=p, **interval(diff)))
    df = pd.DataFrame(rows)
    df['holm_p'] = holm_adjust(df.p)
    return df


def draw(frame, bins, dest):
    fig, axes = plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    a,b,c = axes
    colors = ['#48556b','#007e75','#ac4d14']
    names = ['Team baseline','Per person','Per person + RMS']
    a.plot([.25,1],[.25,1],'--',color='gray')
    for key,color,label in zip(PRIMARY,colors,names):
        valid = bins[(bins.policy == key) & (bins['count'] > 0)]
        a.plot(valid.mean_confidence,valid.accuracy,color=color,alpha=.7)
        a.scatter(valid.mean_confidence,valid.accuracy,s=6+valid['count']**.5,
                  color=color,label=label)
        g = frame[frame.policy == key]
        b.scatter(g.subject,100*g.coverage,color=color,label=label,s=24)
    a.set(title='Calibration across 15 participants',xlabel='Predicted confidence',
          ylabel='Fraction correct')
    a.legend(fontsize=8,loc='upper left')
    b.set(title='All sessions • frozen cutoffs')
    for name,color,label,marker in [('session_source',colors[0],'Source only','o'),
                                     ('session_warmup',colors[1],'Session 1 warm-up','x')]:
        g = frame[frame.policy == name]
        c.scatter(g.subject,100*g.coverage,color=color,label=label,marker=marker)
    c.set(title='Sessions 2 and 3 • separate batches')
    c.legend(fontsize=8)
    for ax in [b,c]:
        ax.axhline(50,color='#888888',ls='--')
        ax.set(xticks=range(1,16,2),ylim=(0,100),xlabel='Held-out participant',ylabel='Coverage (%)')
    fig.savefig(dest/'transfer.png',dpi=180)
    plt.close(fig)


def analyze(cache):
    if sorted(json.loads((cache/'complete.json').read_text())) != sorted(SUBJECTS):
        raise ValueError('Incomplete transfer cache')
    locked = {}
    for sid in sorted(SUBJECTS):
        with np.load(cache/f'{sid}.npz') as data:
            if int(data['target']) != sid:
                raise ValueError('Wrong fold')
            locked[sid] = decisions(data)
    # Only the evaluation pass loads the target truth file.
    rows, pooled, per_session = [], {}, []
    with np.load(cache/'truth.npz') as truth:
        for sid, policies in locked.items():
            test = truth['ids']==sid
            y, sessions = truth['y'][test], truth['sessions'][test]
            with np.load(cache/f'{sid}.npz') as data:
                np.testing.assert_array_equal(data['test_sessions'],sessions)
                np.testing.assert_array_equal(data['ids'],truth['ids'][~test])
                np.testing.assert_array_equal(data['y'],truth['y'][~test])
            for name,d in policies.items():
                labels = y[sessions!=1] if name.startswith('session_') else y
                rows.append(evaluate(name, sid, d, labels))
                pooled.setdefault(name, []).append((d.probabilities, labels))
                if name.startswith('single_session'):
                    for number in (1, 2, 3):
                        ix = sessions == number
                        p = d.probabilities[ix]
                        accepted = d.keep[ix]
                        wrong = p.argmax(1) != y[ix]
                        per_session.append(dict(subject=sid, session=number, policy=name,
                            accuracy=1-wrong.mean(), coverage=accepted.mean(),
                            absolute_gap=abs(accepted.mean()-NOMINAL),
                            risk=wrong[accepted].mean() if accepted.any() else np.nan,
                            ece=expected_calibration_error(p,y[ix])))
    frame = pd.DataFrame(rows)
    base = pd.read_csv('outputs/baseline/primary_subjects.csv').set_index('subject')
    for policy,kind in [('baseline','source'),('baseline_quota','batch')]:
        g = frame[frame.policy==policy].set_index('subject')
        np.testing.assert_array_equal(g.index,base.index)
        np.testing.assert_allclose(g[['accuracy','coverage','risk']],
                                   base[['accuracy','coverage_'+kind,'risk_'+kind]], atol=1e-10)
    summary, bins = [], []
    for name, g in frame.groupby('policy',sort=False):
        p, y = map(np.concatenate,zip(*pooled[name]))
        bins.append(reliability_bins(p,y).assign(policy=name))
        summary.append(dict(policy=name, accuracy=g.accuracy.mean(), ece=g.ece.mean(),
                            pooled_ece=expected_calibration_error(p,y), nll=log_loss(y,p),
                            auroc=g.auroc.mean(), coverage=g.coverage.mean(),
                            low=g.coverage.min(), high=g.coverage.max(),
                            absolute_gap=g.absolute_gap.mean(), mean_risk=g.risk.mean(),
                            pooled_risk=g.errors.sum()/g.accepted.sum() if g.accepted.sum() else np.nan,
                            above_35=int((g.risk>RISK_TARGET).sum()), empty=int(g.risk.isna().sum())))
    result = pd.DataFrame(summary)
    DEST.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DEST/'participants.csv',index=False)
    result.to_csv(DEST/'summary.csv',index=False)
    pd.DataFrame(per_session).to_csv(DEST/'session_check.csv',index=False)
    compare(frame).to_csv(DEST/'paired.csv',index=False)
    binned = pd.concat(bins, ignore_index=True)
    binned.to_csv(DEST/'reliability.csv',index=False)
    draw(frame, binned, DEST)
    print(result.round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path, nargs='?', default=Path('scratch/transfer/full'))
    with threadpool_limits(limits=1):
        analyze(parser.parse_args().cache)
