"""Matched EEG neural controls. Only source folds choose stopping steps."""
import argparse
import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score
from src.review_data import PEOPLE, OUT, choices, verified_data, grouped_splits, team

METHODS = ('source_mlp','dann','dan_style_mmd')
SEEDS = (31, 73, 101)
STEPS = (100,300)
BATCH = 512


def reverse(h, strength):
    return h.detach() + strength*(h.detach()-h)


def mmd(src, tgt):
    """Paired, linear-time Gaussian kernel estimate with three fixed bandwidths."""
    a,b = src[:,::2],src[:,1::2]
    c,d = tgt[:,::2],tgt[:,1::2]
    def kernel(x,y):
        dist = (x-y).square().mean(-1)
        return sum(torch.exp(-s*dist) for s in (0.5,2.,8.))/3
    return (kernel(a,b)+kernel(c,d)-kernel(a,d)-kernel(b,c)).mean(-1)


def fit(x, y, batch, channels, device, steps=STEPS):
    """Train all methods/seeds together with independent parameters and common draws."""
    cols = team._physical_feature_builder(channels)
    scaler = StandardScaler().fit(x[:,cols])
    source, target = [torch.as_tensor(np.ascontiguousarray(scaler.transform(a[:,cols])),
                                     dtype=torch.float32, device=device) for a in (x,batch)]
    labels = torch.as_tensor(y,device=device,dtype=torch.long)
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in SEEDS]
    n = len(SEEDS)
    params = []
    def layer(d, k):
        w = torch.stack([torch.randn(d,k,device=device,generator=g) for g in generators])
        w = torch.nn.Parameter((w * math.sqrt(2/d)).repeat(len(METHODS),1,1))
        b = torch.nn.Parameter(torch.zeros(n*len(METHODS),1,k,device=device))
        params.extend([w,b])
        return lambda a: torch.bmm(a,w)+b
    first, second, task = layer(len(cols),128), layer(128,64), layer(64,4)
    domain1, domain2 = layer(64,32), layer(32,1)
    def features(z):
        return F.relu(second(F.relu(first(z))))
    opt = torch.optim.AdamW(params,lr=.001,weight_decay=.001)
    # One source stream and one unlabeled stream per seed, reused by the three arms.
    def draws(size):
        return torch.stack([torch.randint(size,(max(steps),BATCH),generator=g,device=device)
                            for g in generators],dim=1)
    si,ti = draws(len(source)),draws(len(target))
    domains = torch.cat([torch.zeros(BATCH,device=device),torch.ones(BATCH,device=device)])
    results = []
    for step in range(1,max(steps)+1):
        xs = source[si[step-1]]
        xt = target[ti[step-1]]
        z = torch.cat([xs,xt],1).repeat(len(METHODS),1,1)
        # No shared statistics or gradients between the networks.
        h = features(z)
        pred = task(h[:,:BATCH])
        loss = F.cross_entropy(pred.flatten(0,1),labels[si[step-1]].repeat(3,1).flatten())*(3*n)
        strength = math.tanh(5*(step-1)/max(1,max(steps)-1))
        logits = domain2(F.relu(domain1(reverse(h,strength))))[n:2*n,:,0]
        loss = loss + F.binary_cross_entropy_with_logits(logits,domains.expand_as(logits))*n
        loss = loss + strength*mmd(h[2*n:,:BATCH],h[2*n:,BATCH:]).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in steps:
            with torch.no_grad():
                scores = task(features(target.expand(3*n,-1,-1)))
                if not torch.isfinite(scores).all():
                    raise ValueError('Non-finite neural scores')
                results.append(scores.argmax(-1).cpu().numpy())
    return np.stack(results)


def run_fold(x,y,ids,batch,plan,device):
    inner, outer = plan
    acc = []
    for ch,(tr,va) in zip(inner,grouped_splits(ids,3),strict=True):
        guesses = fit(x[tr],y[tr],x[va],ch,device)
        acc.append((guesses==y[va]).mean(-1))
    mean = np.mean(acc,axis=0)
    # Choose once per method, averaging over the three seeds. Ties favor earlier step.
    best = mean.reshape(len(STEPS),3,3).mean(2).argmax(0).repeat(3)
    all_pred = fit(x,y,batch,outer,device)
    return all_pred[best,np.arange(len(best))], best, mean


def main():
    p = argparse.ArgumentParser()
    p.add_argument('baseline',type=Path)
    p.add_argument('--data',type=Path,default=Path('SEED_IV'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--per-person',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(torch.__version__,torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU',flush=True)
    d = verified_data(args.data)
    ids = d.metadata.subject_id.to_numpy()
    plans = choices(args.baseline, ids)
    if args.per_person:
        # Each participant is a separate unlabeled batch, including inside validation.
        # Standardization uses only that person's features, never other participants.
        for pid in PEOPLE:
            mask=ids==pid
            d.X[mask]=StandardScaler().fit_transform(d.X[mask])
    if args.smoke:
        source = ids!=1
        ch = plans[1][1]
        a = fit(d.X[source],d.y[source],d.X[~source],ch,args.device,(5,))
        b = fit(d.X[source],d.y[source],d.X[~source]+.5,ch,args.device,(5,))
        assert a.shape==b.shape==(1,9,2505)
        # A single source example must be predicted identically if other test rows change.
        v = d.X[~source].copy()
        v[1:] += 5
        c = fit(d.X[source],d.y[source],v,ch,args.device,(5,))
        np.testing.assert_array_equal(a[0,:3,0],c[0,:3,0])
        print('smoke passed')
        return
    locked = {}
    start = time.perf_counter()
    for sid in PEOPLE:
        src=ids!=sid
        locked[sid]=run_fold(d.X[src], d.y[src], ids[src], d.X[~src], plans[sid], args.device)
        print('fold',sid,'seconds',round(time.perf_counter()-start,1),flush=True)
    rows=[]
    for sid,(pred,best,validation) in locked.items():
        truth=d.y[ids==sid]
        for i,guess in enumerate(pred):
            rows.append(dict(subject=sid,method=METHODS[i//3],seed=SEEDS[i%3],
                      steps=STEPS[best[i]],inner_100=validation[0,i],inner_300=validation[1,i],
                      accuracy=(guess==truth).mean(),balanced=balanced_accuracy_score(truth,guess),
                      macro_f1=f1_score(truth,guess,average='macro')))
    OUT.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/('neural_person_seeds.csv' if args.per_person else 'neural_seeds.csv'),index=False)
    print(df.groupby('method')[['accuracy','balanced','macro_f1']].mean())


if __name__=='__main__':
    main()
