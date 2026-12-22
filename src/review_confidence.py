"""Evaluate the new SVM with its own nested temperatures, scores and thresholds."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import log_loss, confusion_matrix
from threadpoolctl import threadpool_limits
from src.review_data import PEOPLE, OUT
from src.review_recalibrate import CACHE
from src.review_thresholds import freeze, evaluate
from src.revision_analysis import expected_calibration_error, reliability_bins, risk_coverage_curve, interval
from src.review_report import contrast, holm_adjust
from src.data_loader import LABEL_NAMES


def lock(sid):
    with np.load(CACHE/f'{sid}.npz') as d:
        if int(d['target'])!=sid:
            raise ValueError('Wrong subject')
        z,test=d['source_scores'],d['test_scores']
        arms=[('person',z,test,False),('person_rms',z,test,True)]
        decisions=freeze(d['ids'],d['y'],sid,arms)
        raw=softmax(test,axis=1)
        for p,_,_,_ in decisions.values():
            np.testing.assert_array_equal(raw.argmax(1),p.argmax(1))
        return raw,decisions


def run():
    if json.loads((CACHE/'complete.json').read_text())!=list(PEOPLE):
        raise ValueError('Incomplete nested replay')
    locked={i:lock(i) for i in PEOPLE}
    ref=pd.read_csv(OUT/'accuracy_subjects.csv').query("method=='individual_validation'").set_index('subject')
    with np.load(CACHE/'truth.npz') as truth:
        frame=evaluate({i:locked[i][1] for i in PEOPLE},truth)
        y=np.concatenate([truth['y'][truth['ids']==i] for i in PEOPLE])
        for i in PEOPLE:
            lab=truth['y'][truth['ids']==i]
            if (locked[i][0].argmax(1)==lab).sum()!=ref.loc[i,'correct']:
                raise ValueError('Wrong classifier')
            with np.load(CACHE/f'{i}.npz') as f:
                np.testing.assert_array_equal(f['y'],truth['y'][truth['ids']!=i])
    predicted=np.concatenate([locked[i][0].argmax(1) for i in PEOPLE])
    labels=[LABEL_NAMES[k] for k in range(4)]
    cm=pd.DataFrame(confusion_matrix(y,predicted,labels=range(4)),index=labels,columns=labels)
    cm.index.name='true_label'
    cm.to_csv(OUT/'candidate_confusion.csv')
    print(cm)
    frame.to_csv(OUT/'candidate_participants.csv',index=False)
    group=frame.groupby(['method','level'])
    stats=group[['coverage','gap','equal_coverage_risk','ece','nll','auroc','auprc','aurc']].mean()
    stats['pooled_risk']=group.errors.sum()/group.accepted.sum()
    stats['empty']=group.accepted.apply(lambda x:int((x==0).sum()))
    stats.to_csv(OUT/'candidate_summary.csv')
    print(stats.xs(.5,level=1).round(4).to_string())
    half=frame[frame.level==.5]
    tests,ci=[],[]
    for metric in ['gap','coverage','equal_coverage_risk','ece','nll','auroc','auprc','aurc']:
        w=half.pivot(index='subject',columns='method',values=metric)
        for name in w:
            ci.append(dict(method=name,metric=metric,**interval(w[name])))
        if metric in ('gap','equal_coverage_risk'):
            for name in ['margin','entropy','person_rms','standardized']:
                tests.append(contrast(w,'person',name,metric,'candidate'))
    tests=pd.DataFrame(tests)
    tests['holm_p']=holm_adjust(tests.p)
    tests.to_csv(OUT/'candidate_paired.csv',index=False)
    # Compare like-for-like acceptance rules across the two classifiers.
    old=pd.read_csv(OUT/'threshold_participants.csv')
    comparisons=[]
    for policy in ('person','person_rms','standardized'):
        prev=old[(old.level==.5)&(old.method==policy)].set_index('subject')
        new=half[half.method==policy].set_index('subject')
        for metric in ('gap','equal_coverage_risk','ece','auroc'):
            if policy=='standardized' and metric!='gap':
                continue  # same within-person ordering and probabilities as person
            wide=pd.DataFrame({'original':prev[metric],'candidate':new[metric]})
            comparisons.append(dict(policy=policy,**contrast(
                wide,'original','candidate',metric,'matched_classifier')))
    comparison=pd.DataFrame(comparisons)
    comparison['holm_p']=holm_adjust(comparison.p)
    comparison.to_csv(OUT/'matched_classifier.csv',index=False)
    pd.DataFrame(ci).to_csv(OUT/'candidate_intervals.csv',index=False)
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    a.plot([.25,1],[.25,1],ls='--',color='gray')
    b.axhline(100*(1-ref.accuracy.mean()),ls='--',color='gray',label='Random retention')
    cal=[]
    bins=[]
    for name,label in [('raw','Before calibration'),('person','Temperature'),
                       ('person_rms','RMS + temperature')]:
        p=np.concatenate([locked[i][0] if name=='raw' else locked[i][1][name][0] for i in PEOPLE])
        cal.append(dict(method=name,pooled_ece=expected_calibration_error(p,y),pooled_nll=log_loss(y,p)))
        r=reliability_bins(p,y).assign(method=name)
        bins.append(r)
        valid=r[r['count']>0]
        a.plot(valid.mean_confidence,valid.accuracy,'o-',label=label)
    for name,label in [('person','Max probability'),('person_rms','RMS + max probability'),
                       ('margin','Margin'),('entropy','Entropy'),('standardized','Standardized uncertainty')]:
        curves=[]
        for sid in PEOPLE:
            p,u,_,_=locked[sid][1][name]
            truth_i=y[(sid-1)*2505:sid*2505]
            curve,_=risk_coverage_curve(p.argmax(1)!=truth_i,u)
            curves.append(curve.risk.to_numpy())
        if name!='standardized':  # same within-person ranking as max probability
            b.plot(curve.coverage*100,100*np.mean(curves,axis=0),label=label)
    a.set(xlabel='Mean confidence',ylabel='Fraction correct',title='Pooled calibration')
    b.set(xlim=(1,100),xlabel='Coverage (%)',ylabel='Mean error among answers (%)',
          title='Risk at equal coverage per person')
    for ax in (a,b):
        ax.legend(fontsize=8)
        ax.grid(alpha=.18)
    fig.savefig(OUT/'candidate_confidence.png',dpi=150)
    plt.close(fig)
    pd.concat(bins).to_csv(OUT/'candidate_bins.csv',index=False)
    pd.DataFrame(cal).to_csv(OUT/'candidate_calibration.csv',index=False)
    print(pd.DataFrame(cal))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
