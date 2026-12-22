"""Accuracy-only study. All windows count. No abstention or fitted temperatures."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from src.review_data import PEOPLE, OUT, choices, verified_data, grouped_splits, team
from src.revision_experiments import CS, LAMS, StandardScaler, LinearSVC
from src.transfer import normalize

GRID = [(c,l) for c in CS for l in LAMS]


def per_person_scores(x, y, batch, batch_ids, channels, seed, configs):
    cols=team._physical_feature_builder(channels)
    scaler=StandardScaler().fit(x[:,cols])
    source=scaler.transform(x[:,cols])
    models={c:LinearSVC(C=c,dual=False,random_state=seed,max_iter=2000,tol=1e-2).fit(source,y)
            for c in sorted({c for c,_ in configs})}
    logits={cfg:np.empty((len(batch),4)) for cfg in configs}
    for person in np.unique(batch_ids):
        test=batch_ids==person
        raw=scaler.transform(batch[test][:,cols])
        for lam in sorted({lam for _,lam in configs}):
            aligned=team.align_target_features(source,raw,'coral',lam)
            for c,clf in models.items():
                if (c,lam) in logits:
                    logits[c,lam][test]=clf.decision_function(aligned)
    return logits


def predict(x, y, ids, batch, sid, plan, original):
    if set(ids)!=set(PEOPLE)-{sid}:
        raise ValueError('Outer isolation failed')
    inner,outer=plan
    validation=[]
    for (tr,va),ch in zip(grouped_splits(ids,3),inner,strict=True):
        scores=per_person_scores(x[tr],y[tr],x[va],ids[va],ch,42+sid,GRID)
        for person in np.unique(ids[va]):
            mask=ids[va]==person
            validation.append([(scores[cfg][mask].argmax(1)==y[va][mask]).mean() for cfg in GRID])
    if len(validation)!=14:
        raise ValueError('Missing validation participant')
    avg=np.mean(validation,axis=0)
    best=[GRID[j] for j in np.argsort(-avg,kind='stable')[:3]]
    target_ids=np.full(len(batch),sid)
    logits=per_person_scores(x,y,batch,target_ids,outer,42+sid,list(dict.fromkeys(best+[original])))
    # Center scores within each window and normalize by each model's batch RMS
    # before equal averaging. No labeled target examples and no rejection.
    combined=np.mean([normalize(logits[cfg],target_ids) for cfg in best],axis=0)
    predictions={'baseline':logits[original].argmax(1),
                 'individual_validation':logits[best[0]].argmax(1),
                 'top3':combined.argmax(1)}
    return predictions,avg,best


def fit_fold(x,y,ids,sid,plan,original):
    tr=ids!=sid
    return predict(x[tr],y[tr],ids[tr],x[~tr],sid,plan,original)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('baseline',type=Path)
    p.add_argument('--data',type=Path,default=Path('SEED_IV'))
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    d=verified_data(args.data)
    ids=d.metadata.subject_id.to_numpy()
    plans=choices(args.baseline,ids)
    configs=pd.read_csv('outputs/baseline/choices.csv').query("condition=='joint'").set_index('subject')
    original={i:(configs.loc[i,'C'],configs.loc[i,'regularization']) for i in PEOPLE}
    targets=PEOPLE[:1] if args.smoke else PEOPLE
    with parallel_config(backend='loky',inner_max_num_threads=1):
        locked=Parallel(n_jobs=1 if args.smoke else args.workers,verbose=10)(
            delayed(fit_fold)(d.X,d.y,ids,i,plans[i],original[i]) for i in targets)
    rows,params=[],[]
    for sid,(predictions,avg,best) in zip(targets,locked,strict=True):
        # Verify the replay against every original prediction, not just aggregate accuracy.
        old=pd.read_csv(args.baseline/f'nested_{sid}.csv',usecols=['condition','z0','z1','z2','z3'])
        ref=old[old.condition=='joint'][['z0','z1','z2','z3']].to_numpy().argmax(1)
        np.testing.assert_array_equal(predictions['baseline'],ref)
        truth=d.y[ids==sid]
        for name,pred in predictions.items():
            if len(pred)!=2505:
                raise ValueError('Missing target predictions')
            rows.append(dict(subject=sid,method=name,windows=len(pred),correct=int((truth==pred).sum()),
                        accuracy=(truth==pred).mean(),balanced=balanced_accuracy_score(truth,pred),
                        macro_f1=f1_score(truth,pred,average='macro')))
        for cfg,score in zip(GRID,avg):
            params.append(dict(subject=sid,C=cfg[0],regularization=cfg[1],inner_accuracy=score,
                               baseline=cfg==original[sid],rank_in_three=best.index(cfg)+1 if cfg in best else 0))
    if args.smoke:
        print('Verified fold 1, all 2505 baseline predictions')
        return
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(params).to_csv(OUT/'accuracy_grid.csv',index=False)
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'accuracy_subjects.csv',index=False)
    print(scores.groupby('method')[['accuracy','balanced','macro_f1']].mean())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
