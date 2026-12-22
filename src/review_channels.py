"""Rebuild all source-only rankings and measure selection stability without reusing them for fitting."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from src.review_data import OUT, PEOPLE, choices, verified_data, grouped_splits, team


def refit(x, y, ids, sid, cache):
    src = np.flatnonzero(ids!=sid)
    parts = [('outer',src)]
    for i,(train,_) in enumerate(grouped_splits(ids[src],3),1):
        parts.append((f'calibration_{i}',src[train]))
    audit = json.loads((cache/f'nested_{sid}.json').read_text())
    records=[]
    for key,idx in parts:
        stage=audit[key]
        select=team._make_fold_selector('stability_aware',32,42,sid,0,key)
        fits=[(idx,stage['channels'])]
        fits.extend((idx[tr],split['channels']) for (tr,_),split in
                    zip(grouped_splits(ids[idx],3),stage['splits'],strict=True))
        for j,(train,expected) in enumerate(fits):
            if sid in ids[train]:
                raise ValueError('Target in selector')
            meta=pd.DataFrame({'subject_id':ids[train]})
            actual=select(x[train],y[train],meta)
            np.testing.assert_array_equal(actual,expected,err_msg=f'{sid} {key} {j}')
            records.append(dict(subject=sid,stage=key,split=j,train_subjects=len(set(ids[train])),
                                matched=True))
    return records


def overlap(a,b):
    k=len(a)
    if k!=len(b) or not 0<k<62:
        raise ValueError('Invalid electrode counts')
    both=len(a&b)
    expected=k*k/62
    return dict(shared=both,jaccard=both/len(a|b),adjusted=(both-expected)/(k-expected))


def describe(names):
    frame=pd.read_csv('outputs/baseline/channel_selections.csv')
    pairs,counts=[],[]
    for key in ['stable_8','stable_16','stable_32','stable_48','anova','variance']:
        sets={r.subject:set(json.loads(r.channels)) for r in frame.itertuples() if r.condition==key}
        if set(sets)!=set(PEOPLE):
            raise ValueError('Missing participants')
        for a,b in combinations(PEOPLE,2):
            pairs.append(dict(method=key,first=a,second=b,**overlap(sets[a],sets[b])))
        for i,name in enumerate(names):
            counts.append(dict(method=key,channel=name,index=i,folds=sum(i in s for s in sets.values())))
    p=pd.DataFrame(pairs)
    p.to_csv(OUT/'channel_pairs.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'channel_frequency.csv',index=False)
    print(p.groupby('method')[['shared','jaccard','adjusted']].mean())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path)
    parser.add_argument('--data',type=Path,default=Path('SEED_IV'))
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    data=verified_data(args.data)
    ids=data.metadata.subject_id.to_numpy()
    choices(args.baseline,ids)
    if args.smoke:
        with threadpool_limits(limits=1):
            print(len(refit(data.X,data.y,ids,1,args.baseline)),'rankings verified')
    else:
        with parallel_config(backend='loky',inner_max_num_threads=1):
            groups=Parallel(n_jobs=args.workers,verbose=10)(
                delayed(refit)(data.X,data.y,ids,i,args.baseline) for i in PEOPLE)
        OUT.mkdir(exist_ok=True,parents=True)
        pd.DataFrame(sum(groups,[])).to_csv(OUT/'selection_audit.csv',index=False)
        describe(data.channels)
