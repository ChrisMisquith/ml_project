"""Fully nested confidence estimates for the individual-validation SVM candidate."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from src.review_accuracy import GRID, per_person_scores
from src.review_data import PEOPLE, OUT, choices, verified_data, grouped_splits

CACHE=Path('scratch/review_scores')


def subfit(x,y,ids,held,held_ids,stage,seed):
    if set(ids)&set(held_ids) or sorted(set(ids))!=sorted(stage['sources']):
        raise ValueError('Source overlap or wrong fit partition')
    results=[]
    for (tr,va),s in zip(grouped_splits(ids,3),stage['splits'],strict=True):
        if set(s['train'])!=set(ids[tr]) or set(s['valid'])!=set(ids[va]):
            raise ValueError('Inner source mismatch')
        logits=per_person_scores(x[tr],y[tr],x[va],ids[va],s['channels'],seed,GRID)
        for person in np.unique(ids[va]):
            mask=ids[va]==person
            results.append([(logits[c][mask].argmax(1)==y[va][mask]).mean() for c in GRID])
    means=np.mean(results,axis=0)
    best=GRID[int(np.argmax(means))]
    z=per_person_scores(x,y,held,held_ids,stage['channels'],seed,[best])[best]
    return z,best,means


def calibration_fold(x,y,ids,sid,i,base):
    # Strip the outer person before constructing any source splits.
    src=ids!=sid
    x,y,ids=x[src],y[src],ids[src]
    idx=list(grouped_splits(ids,3))
    tr,va=idx[i-1]
    stage=json.loads((base/f'nested_{sid}.json').read_text())[f'calibration_{i}']
    if sorted(set(ids[va]))!=sorted(stage['scored']) or sid in ids:
        raise ValueError('Invalid calibration subjects')
    z,best,means=subfit(x[tr],y[tr],ids[tr],x[va],ids[va],stage,42+sid*100+i)
    return sid,i,va,z,best,means


def outer_fold(x,y,ids,sid,channels,selected):
    src=ids!=sid
    config=selected[sid]
    z=per_person_scores(x[src],y[src],x[~src],ids[~src],channels,42+sid,[config])
    return z[config]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path)
    parser.add_argument('--data',type=Path,default=Path('SEED_IV'))
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    d=verified_data(args.data)
    ids=d.metadata.subject_id.to_numpy()
    plans=choices(args.baseline,ids)
    grid=pd.read_csv(OUT/'accuracy_grid.csv',converters={'inner_accuracy':float})
    selected={}
    for sid in PEOPLE:
        block=grid[grid.subject==sid]
        if list(zip(block.C,block.regularization))!=GRID:
            raise ValueError('Grid mismatch')
        best=block.iloc[block.inner_accuracy.to_numpy().argmax()]
        if best.rank_in_three!=1:
            raise ValueError('Selection mismatch')
        selected[sid]=(best.C,best.regularization)
    CACHE.mkdir(parents=True,exist_ok=True)
    (CACHE/'complete.json').unlink(missing_ok=True)
    with parallel_config(backend='loky',inner_max_num_threads=1), Parallel(
            n_jobs=args.workers,verbose=10,batch_size=1,temp_folder=str(CACHE)) as runner:
        replay=runner(delayed(calibration_fold)(d.X,d.y,ids,sid,i,args.baseline)
                      for sid in PEOPLE for i in (1,2,3))
        test=runner(delayed(outer_fold)(d.X,d.y,ids,sid,plans[sid][1],selected) for sid in PEOPLE)
    records=[]
    for sid,target in zip(PEOPLE,test,strict=True):
        src=ids!=sid
        oof=np.full((src.sum(),4),np.nan)
        for person,i,va,z,best,means in replay:
            if person!=sid:
                continue
            if np.isfinite(oof[va]).any():
                raise ValueError('Repeated source prediction')
            oof[va]=z
            for cfg,score in zip(GRID,means):
                records.append(dict(subject=sid,calibration_fold=i,C=cfg[0],regularization=cfg[1],
                                    inner_accuracy=score,chosen=best==cfg))
        if not np.isfinite(oof).all() or not np.isfinite(target).all():
            raise ValueError('Missing scores')
        np.savez(CACHE/f'{sid}.npz',ids=ids[src],y=d.y[src],target=sid,source_scores=oof,test_scores=target)
    pd.DataFrame(records).to_csv(OUT/'recalibration_grid.csv',index=False)
    np.savez(CACHE/'truth.npz',ids=ids,y=d.y)
    (CACHE/'complete.json').write_text(json.dumps(PEOPLE))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
