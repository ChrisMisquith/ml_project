"""Exploratory accuracy-only controls using the same source splits, channels and CORAL grid."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits
from src.review_data import OUT, PEOPLE, choices, verified_data, grouped_splits, team
from src.review_accuracy import GRID, LAMS, per_person_scores
from src.review_report import contrast, interval, holm_adjust

FAMILIES={'ridge':(.0001,.01,.1,1.),'lda':(.01,.1,.5,.9)}
CANDIDATES=[(m,v,l) for m,values in FAMILIES.items() for v in values for l in LAMS]


def alternatives(x,y,batch,batch_ids,channels,configs):
    cols=team._physical_feature_builder(channels)
    scaler=StandardScaler().fit(x[:,cols])
    source=scaler.transform(x[:,cols])
    models={}
    for name,v,_ in configs:
        if (name,v) not in models:
            model=(RidgeClassifier(alpha=len(y)*v) if name=='ridge'
                   else LinearDiscriminantAnalysis(solver='lsqr',shrinkage=v))
            models[name,v]=model.fit(source,y)
    outputs={cfg:np.empty(len(batch),dtype=int) for cfg in configs}
    for pid in np.unique(batch_ids):
        mask=batch_ids==pid
        target=scaler.transform(batch[mask][:,cols])
        for lam in sorted({c[2] for c in configs}):
            aligned=team.align_target_features(source,target,'coral',lam)
            for key,model in models.items():
                cfg=(*key,lam)
                if cfg in outputs:
                    outputs[cfg][mask]=model.predict(aligned)
    return outputs


def select(inner):
    if not np.isfinite(list(inner.values())).all():
        raise ValueError('Invalid configuration scores')
    winners={name:max((k for k in inner if k[0]==name),key=inner.get)
             for name in ('svm','ridge','lda')}
    return winners,max(winners,key=lambda m:inner[winners[m]])


def fold(x,y,ids,sid,plan,svm_scores):
    idx=ids!=sid
    batch=x[~idx]
    x,y,ids=x[idx],y[idx],ids[idx]
    if set(ids)!=set(PEOPLE)-{sid} or list(svm_scores)!=[('svm',*cfg) for cfg in GRID]:
        raise ValueError('Bad fold')
    rows=[]
    for (tr,va),ch in zip(grouped_splits(ids,3),plan[0],strict=True):
        preds=alternatives(x[tr],y[tr],x[va],ids[va],ch,CANDIDATES)
        for pid in np.unique(ids[va]):
            mask=ids[va]==pid
            rows.append([(preds[c][mask]==y[va][mask]).mean() for c in CANDIDATES])
    if len(rows)!=14:
        raise ValueError('Expected fourteen validation participants')
    inner=dict(svm_scores)
    inner.update(zip(CANDIDATES,np.mean(rows,axis=0)))
    # Match the resolution of validation accuracy for 14 x 2505 windows.
    winners,best=select({k:round(v,12) for k,v in inner.items()})
    target=np.full(len(batch),sid)
    cfg=winners['svm'][1:]
    scores=per_person_scores(x,y,batch,target,plan[1],42+sid,[cfg])
    pred={'svm':scores[cfg].argmax(1)}
    controls=alternatives(x,y,batch,target,plan[1],[winners['ridge'],winners['lda']])
    for key,guess in controls.items():
        pred[key[0]]=guess
    pred['nested_family']=pred[best]
    return pred,best,winners,inner


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path)
    parser.add_argument('--data',type=Path,default=Path('SEED_IV'))
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    d=verified_data(args.data)
    ids=d.metadata.subject_id.to_numpy()
    plans=choices(args.baseline,ids)
    grid=pd.read_csv(OUT/'accuracy_grid.csv')
    scores={i:{('svm',r.C,r.regularization):r.inner_accuracy
                  for r in grid[grid.subject==i].itertuples()} for i in PEOPLE}
    with parallel_config(backend='loky',inner_max_num_threads=1):
        runs=Parallel(n_jobs=args.workers,verbose=10)(delayed(fold)(
            d.X,d.y,ids,i,plans[i],scores[i]) for i in PEOPLE)
    rows,params=[],[]
    for i,(pred,best,winners,inner) in zip(PEOPLE,runs,strict=True):
        truth=d.y[ids==i]
        for name,p in pred.items():
            chosen=best if name=='nested_family' else name
            rows.append(dict(subject=i,method=name,selected=chosen,correct=int((p==truth).sum()),
                        accuracy=(p==truth).mean(),balanced=balanced_accuracy_score(truth,p),
                        macro_f1=f1_score(truth,p,average='macro')))
        for (method,v,l),acc in inner.items():
            params.append(dict(subject=i,method=method,parameter=v,regularization=l,
                         inner_accuracy=acc,chosen=winners[method]==(method,v,l)))
    df=pd.DataFrame(rows)
    w=df.pivot(index='subject',columns='method',values='accuracy')
    base=pd.read_csv(OUT/'accuracy_subjects.csv').pivot(index='subject',columns='method',values='accuracy')
    np.testing.assert_allclose(w.svm,base.individual_validation)
    w['baseline']=base.baseline
    pairs=pd.DataFrame([contrast(w,r,m,'accuracy','linear') for r in ('svm','baseline')
                        for m in ('ridge','lda','nested_family')])
    pairs['holm_p']=holm_adjust(pairs.p)
    pairs.to_csv(OUT/'linear_paired.csv',index=False)
    pd.DataFrame(params).to_csv(OUT/'linear_grid.csv',index=False)
    df.to_csv(OUT/'linear_subjects.csv',index=False)
    summary=pd.DataFrame([dict(method=m,**interval(w[m])) for m in w])
    summary.to_csv(OUT/'linear_intervals.csv',index=False)
    print(summary)
    print(df[df.method=='nested_family'].selected.value_counts())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
