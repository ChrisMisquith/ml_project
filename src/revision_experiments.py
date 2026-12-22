"""Checkpointed controls for the team's 32-electrode nested CORAL experiment."""
from pathlib import Path
import hashlib
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from src import evaluate_nested_loso as team
from src.nested_loso import grouped_splits
from src.channel_selection import select_random_channels, select_anova_channels, select_variance_channels

CS = (.0005, .001, .005, .01)
LAMS = team.CORAL_LAMBDA_SWEEP
GRIDS = {mode: [(mode, 1.)] for mode in ('none','target_zscore','mean_only','covariance_only')}
GRIDS.update({f'coral_{v:g}': [('coral',v)] for v in LAMS})
GRIDS['joint'] = [('coral',v) for v in LAMS]
Q = (.2,.25,.3,.5,.6,.7,.8,.9,1.)
ROOT = Path('outputs/revision')
KEYS = ['subject_id','session_id','trial_id','window_id']


def scores(x, y, batch, channels, seed, configs):
    # Alignment changes only target features. Fit the same source SVM once per C.
    cols = team._physical_feature_builder(channels)
    scaler = StandardScaler().fit(x[:, cols])
    source = scaler.transform(x[:, cols])
    target = scaler.transform(batch[:, cols])
    models = {c: LinearSVC(C=c, dual=False, random_state=seed, max_iter=2000,
                           tol=1e-2).fit(source,y) for c in sorted({cfg[0] for cfg in configs})}
    for mode, lam in sorted({cfg[1:] for cfg in configs}):
        aligned = team.align_target_features(source,target,mode,lam)
        for c, clf in models.items():
            if (c,mode,lam) in configs:
                yield (c,mode,lam), clf.decision_function(aligned)


def fit_stage(x, y, meta, batch, target, stage, seed):
    selector = team._make_fold_selector('stability_aware',32,42,target,0,stage)
    ids = meta.subject_id.to_numpy()
    configs = list(dict.fromkeys((c,m,l) for c in CS for grid in GRIDS.values() for m,l in grid))
    validation = {cfg: [] for cfg in configs}
    splits = []
    for tr, va in grouped_splits(ids,3):
        ch = selector(x[tr],y[tr],meta.iloc[tr].reset_index(drop=True))
        splits.append(dict(train=np.unique(ids[tr]).tolist(),valid=np.unique(ids[va]).tolist(),
                           channels=ch))
        for cfg,z in scores(x[tr],y[tr],x[va],ch,seed,configs):
            validation[cfg].append(float((z.argmax(1)==y[va]).mean()))
    means = {cfg:float(np.mean(vals)) for cfg,vals in validation.items()}
    winners = {name:max([(c,m,l) for c in CS for m,l in grid], key=means.get)
               for name,grid in GRIDS.items()}
    ch = selector(x,y,meta)
    logits = dict(scores(x,y,batch,ch,seed,set(winners.values())))
    audit = dict(sources=np.unique(ids).tolist(),splits=splits,channels=ch,winners=winners,
                 accuracy={str(k):v for k,v in means.items()})
    return {k:logits[v] for k,v in winners.items()}, audit


def nested(x, y, meta, batch, target):
    ids = meta.subject_id.to_numpy()
    assert target not in ids and len(np.unique(ids))==14
    oof = {name:np.full((len(y),4),np.nan) for name in GRIDS}
    audit = {}
    for i,(tr,va) in enumerate(grouped_splits(ids,3),1):
        key = f'calibration_{i}'
        z,audit[key] = fit_stage(x[tr],y[tr],meta.iloc[tr].reset_index(drop=True),
                                 x[va],target,key,42+target*100+i)
        audit[key]['scored'] = np.unique(ids[va]).tolist()
        for name in GRIDS:
            oof[name][va] = z[name]
    final,audit['outer'] = fit_stage(x,y,meta,batch,target,'outer',42+target)
    audit['policies'] = {}
    frames = []
    for name,s in oof.items():
        assert np.isfinite(s).all()
        cross,_ = team.cross_fit_calibration(s,y,ids,team.GroupSafeTemperatureScalingCalibrator,n_splits=3)
        cuts = team.training_uncertainty_thresholds(cross,Q)
        cal = team.GroupSafeTemperatureScalingCalibrator().fit(s,y)
        audit['policies'][name] = dict(temperature=float(cal.temperature_),thresholds=cuts)
        p = cal.predict_proba(final[name])
        f = pd.DataFrame(p,columns=[f'p{i}' for i in range(4)])
        f[[f'z{i}' for i in range(4)]] = final[name]
        f['condition'] = name
        for q,t in cuts.items():
            f[f'accept_{int(q*100)}'] = (1-p.max(1))<=t
        frames.append(f)
    return pd.concat(frames,ignore_index=True),audit


def ablate(x,y,meta,batch,target):
    # Use one ranking across the budgets to change only the cut point.
    from src.channel_selection import compute_inner_grouped_permutation_importance, compute_channel_stability_scores
    seed = team._derive_split_seed(42,target,'outer',32,0,meta.subject_id.unique())
    _,ranks,imp = compute_inner_grouped_permutation_importance(x,y,meta,seed=seed)
    order = compute_channel_stability_scores(imp,ranks)['rank_order']
    selections = {f'stable_{k}': sorted(order[:k].tolist()) for k in (8,16,32,48)}
    selections.update(all_62=list(range(62)),anova=select_anova_channels(x,y,32)[0],
                      variance=select_variance_channels(x,32)[0])
    for seed in range(4200,4210):
        selections[f'random_{seed}'] = select_random_channels(32,seed)
    results = {}
    for name,ch in selections.items():
        _,z = next(scores(x,y,batch,ch,42+target,{(.001,'coral',1.)}))
        results[name] = z.argmax(1)
    return pd.DataFrame(results), selections


def fold(x,y,meta,target,kind,cache):
    stem = cache / f'{kind}_{target}'
    if stem.with_suffix('.csv').exists() and stem.with_suffix('.json').exists():
        return
    tr = (meta.subject_id!=target).to_numpy()
    fn = nested if kind=='nested' else ablate
    frame,audit = fn(x[tr],y[tr],meta.iloc[tr].reset_index(drop=True),x[~tr],target)
    frame[KEYS+['label']] = np.tile(meta.loc[~tr,KEYS+['label']].to_numpy(),
                                      (len(frame)//sum(~tr),1))
    stem.with_suffix('.json').write_text(json.dumps(audit,indent=2))
    tmp = stem.with_suffix('.tmp')
    frame.to_csv(tmp,index=False)
    tmp.replace(stem.with_suffix('.csv'))
    print('Saved',kind,target,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path('.'))
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    folder = args.project / 'SEED_IV'
    ref = json.loads((Path(__file__).resolve().parents[1]/'paper/feature_hashes.json').read_text())
    actual = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (folder/'eeg_feature_smooth').glob('*/*.mat')}
    if len(actual)!=45 or actual!=ref:
        raise ValueError('SEED-IV manifest mismatch')
    d = team.load_seed_iv_dataset(data_dir_override=folder)
    assert d.X.shape==(37575,310) and not d.metadata.duplicated(KEYS).any()
    assert (d.metadata.groupby(['subject_id','session_id']).size().unstack().values==[851,832,822]).all()
    assert np.array_equal(d.metadata.label.to_numpy(),d.y)
    scratch = Path('scratch/revision')
    scratch.mkdir(parents=True,exist_ok=True)
    h = hashlib.sha256()
    for a in (d.X,d.y,d.metadata[KEYS].to_numpy()):
        h.update(a.tobytes())
    for name in ('revision_experiments','evaluate_nested_loso','nested_loso','calibration','channel_selection','channel_features'):
        h.update(Path(f'src/{name}.py').read_bytes())
    cache = scratch / h.hexdigest()
    cache.mkdir(exist_ok=True)
    print(cache,flush=True)
    with parallel_config(backend='loky',inner_max_num_threads=1,temp_folder=str(scratch)):
        Parallel(n_jobs=args.workers,verbose=10,batch_size=1)(
            delayed(fold)(d.X,d.y,d.metadata,t,k,cache)
            for k in ('ablation','nested') for t in range(1,16))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
