"""A two-by-two calibration study and alternative frozen cutoffs, using private transfer replays."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from src.review_data import PEOPLE, OUT
from src.transfer import calibrate, normalize
from src.revision_analysis import quota
from src.analyze_uncertainty import (uncertainty_from_probabilities, error_detection_metrics,
                                      risk_coverage_curve, expected_calibration_error)

LEVELS=(.2,.3,.5,.7,.9)
ARMS=('baseline','rms_only','person','person_rms')


def standardize(values, groups):
    result=np.empty_like(values,dtype=float)
    for i in np.unique(groups):
        idx=groups==i
        v=values[idx]
        result[idx]=(v-v.mean())/max(v.std(),1e-10)
    return result


def lock(data, sid):
    """Construct every cutoff from cross-fitted sources before evaluating outcomes."""
    ids,y=data['ids'],data['y']
    if int(data['target'])!=sid or set(ids)!=set(PEOPLE)-{sid}:
        raise ValueError('Mismatched source ids')
    oof,outer=data['oof'],data['outer']
    if not np.isfinite(oof).all() or not np.isfinite(outer).all():
        raise ValueError('Nonfinite scores')
    np.testing.assert_array_equal(outer[0],outer[1])
    return freeze(ids,y,sid,[(name,oof[index],outer[index],rms)
                             for name,index,rms in zip(ARMS,(0,0,1,1),(False,True,False,True),strict=True)])


def freeze(ids,y,sid,arms):
    """Freeze a set of policies using only training labels and unlabeled test scores."""
    if set(ids)!=set(PEOPLE)-{sid} or sid not in PEOPLE:
        raise ValueError('Invalid calibration subjects')
    result={}
    for name,z,test,rms in arms:
        one=np.full(len(test),sid)
        if rms:
            z,test=normalize(z,ids),normalize(test,one)
        cross,p,t=calibrate(z,y,ids,test)
        src=uncertainty_from_probabilities(cross)
        dst=uncertainty_from_probabilities(p)
        for method,key in [(name,'max_probability_uncertainty'),
                           ('margin','margin_uncertainty'),('entropy','predictive_entropy'),
                           ('standardized','max_probability_uncertainty')]:
            if method!=name and name!='person':
                continue
            a,b=src[key],dst[key]
            if method=='standardized':
                a,b=standardize(a,ids),standardize(b,one)
            result[method]=(p,b,t,np.quantile(a,LEVELS))
    return result


def prepare(cache,sid):
    with np.load(cache/f'{sid}.npz') as f:
        return lock(dict(f),sid)


def evaluate(locked,truth):
    rows=[]
    for sid,methods in locked.items():
        labels=truth['y'][truth['ids']==sid]
        if len(labels)!=2505:
            raise ValueError('Wrong cohort')
        for name,(p,u,t,cuts) in methods.items():
            err=p.argmax(1)!=labels
            _,aurc=risk_coverage_curve(err,u)
            metrics=dict(ece=expected_calibration_error(p,labels),nll=log_loss(labels,p),
                         aurc=aurc,**error_detection_metrics(err,u))
            for q,cut in zip(LEVELS,cuts,strict=True):
                mask=u<=cut
                fixed=quota(u,q)
                rows.append(dict(subject=sid,method=name,level=q,temperature=t,
                    threshold=cut,coverage=mask.mean(),gap=abs(mask.mean()-q),
                    accepted=int(mask.sum()),errors=int(err[mask].sum()),
                    risk=err[mask].mean() if mask.any() else np.nan,
                    equal_coverage_risk=err[fixed].mean(),**metrics))
    return pd.DataFrame(rows)


def run(cache,workers):
    with parallel_config(backend='loky',inner_max_num_threads=1):
        results=Parallel(n_jobs=workers,verbose=10)(delayed(prepare)(cache,i) for i in PEOPLE)
    with np.load(cache/'truth.npz') as truth:
        for sid in PEOPLE:
            train=truth['ids']!=sid
            with np.load(cache/f'{sid}.npz') as f:
                for key in ['ids','y','sessions']:
                    np.testing.assert_array_equal(f[key],truth[key][train])
                np.testing.assert_array_equal(f['test_sessions'],truth['sessions'][~train])
        df=evaluate(dict(zip(PEOPLE,results,strict=True)),truth)
    old=pd.read_csv('outputs/baseline_transfer/participants.csv')
    for name in ('baseline','person','person_rms'):
        a=df[(df.method==name)&(df.level==.5)].set_index('subject')
        b=old[old.policy==name].set_index('subject')
        cols=['coverage','errors','accepted','ece','nll','temperature']
        np.testing.assert_allclose(a[cols],b.loc[a.index,cols],atol=1e-10)
    OUT.mkdir(exist_ok=True,parents=True)
    df.to_csv(OUT/'threshold_participants.csv',index=False)
    group=df.groupby(['method','level'])
    summary=group[['coverage','gap','equal_coverage_risk','ece','nll','auroc','auprc','aurc']].mean()
    summary['pooled_risk']=group.errors.sum()/group.accepted.sum()
    summary['empty']=group.accepted.apply(lambda x:int((x==0).sum()))
    summary.to_csv(OUT/'threshold_summary.csv')
    print(summary.xs(.5,level=1).round(4).to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('scratch/transfer/full'))
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.cache,args.workers)
