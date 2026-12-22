"""Participant-level summaries. Input is one complete revision_experiments cache."""
from pathlib import Path
import argparse
import ast
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from scipy.special import softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.revision_experiments import ROOT, Q, KEYS, GRIDS, CS
from src.analyze_coral_statistics import exact_wilcoxon_signed_rank, holm_adjust
from src.analyze_uncertainty import (expected_calibration_error, reliability_bins,
    uncertainty_from_probabilities, error_detection_metrics, risk_coverage_curve,
    UNCERTAINTY_MEASURES)


def interval(values):
    x = np.asarray(values,dtype=float)
    assert len(x)==15 and np.isfinite(x).all()
    mean = x.mean()
    d = t.ppf(.975,14)*x.std(ddof=1)/np.sqrt(15)
    return dict(mean=mean,low=mean-d,high=mean+d)


def stats(frame,reference,prefix):
    rows,tests=[],[]
    assert not frame.duplicated(['condition','subject']).any()
    for metric in frame.columns.difference(['condition','subject']):
        wide = frame.pivot(index='subject',columns='condition',values=metric)
        for col in wide:
            rows.append(dict(metric=metric,condition=col,**interval(wide[col])))
            if col!=reference:
                diff = (wide[reference]-wide[col]).round(12)
                w,p = exact_wilcoxon_signed_rank(diff)
                tests.append(dict(metric=metric,reference=reference,against=col,W=w,p=p,**interval(diff)))
    contrasts = pd.DataFrame(tests)
    for _,part in contrasts.groupby('metric'):
        contrasts.loc[part.index,'holm_p'] = holm_adjust(part.p)
    contrasts.to_csv(ROOT/f'{prefix}_paired.csv',index=False)
    pd.DataFrame(rows).to_csv(ROOT/f'{prefix}_ci.csv',index=False)
    frame.to_csv(ROOT/f'{prefix}_subjects.csv',index=False)


def classification(y,p):
    return dict(accuracy=accuracy_score(y,p),balanced=balanced_accuracy_score(y,p),
                macro_f1=f1_score(y,p,average='macro'))


def cohort(df,i,n=1):
    assert len(df)==2505*n and set(df.subject_id)=={i}
    assert df.groupby('session_id').size().tolist()==[851*n,832*n,822*n]
    assert set(df.label)==set(range(4))


def channels(cache):
    rows=[]
    selection=[]
    for i in range(1,16):
        df=pd.read_csv(cache/f'ablation_{i}.csv')
        cohort(df,i)
        assert not df.duplicated(KEYS).any()
        spec=json.loads((cache/f'ablation_{i}.json').read_text())
        assert len(spec)==17
        for name,chs in spec.items():
            assert len(set(chs))==len(chs) and set(chs)<=set(range(62))
            selection.append(dict(subject=i,condition=name,channels=json.dumps(chs)))
            rows.append(dict(subject=i,condition=name,**classification(df.label,df[name])))
    raw=pd.DataFrame(rows)
    pd.DataFrame(selection).to_csv(ROOT/'channel_selections.csv',index=False)
    random=raw.condition.str.startswith('random_')
    raw[random].to_csv(ROOT/'random_replicates.csv',index=False)
    means=raw[random].groupby('subject',as_index=False).mean(numeric_only=True)
    frame=pd.concat([raw[~random],means.assign(condition='random_mean')],ignore_index=True)
    stats(frame,'stable_32','channels')
    order=['stable_8','stable_16','stable_32','stable_48','all_62']
    wide=frame.pivot(index='subject',columns='condition',values='accuracy')[order]
    fig,ax=plt.subplots(figsize=(7,4))
    xx=[8,16,32,48,62]
    ax.plot(xx,100*wide.T,color='#d1dce2',lw=.7)
    ax.errorbar(xx,100*wide.mean(),yerr=100*wide.sem()*t.ppf(.975,14),fmt='o-',
                capsize=4,lw=2,color='#006b73',label='Mean and 95% t interval')
    ax.set(xlabel='Electrodes',xticks=xx,ylabel='Participant accuracy (%)',
           title='Fixed C = 0.001 and λ = 1 across channel counts')
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'channels.png',dpi=170)
    plt.close(fig)


def quota(u,q):
    # One batch per held-out subject. Stable ties follow the original window order.
    mask=np.zeros(len(u),dtype=bool)
    mask[np.argsort(u,kind='stable')[:int(np.floor(q*len(u)+.5))]]=True
    return mask


def plot_transfer(cover,metrics):
    primary=metrics.query("condition=='joint'").set_index('subject')
    transfer=cover[cover.nominal==.5].pivot(index='subject',columns='policy',
                                           values=['coverage','risk'])
    assert primary.index.equals(transfer.index)
    transfer.columns=['_'.join(c) for c in transfer.columns]
    primary=primary.join(transfer)
    primary.to_csv(ROOT/'primary_subjects.csv')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    ax.bar(primary.index,primary.accuracy*100,color='#185872',width=.7)
    ax.axhline(primary.accuracy.mean()*100,ls='--',lw=1,color='#c74b18',label='Mean')
    ax.set(ylabel='Accuracy (%)',title='32 selected electrodes, tuned C and λ')
    for policy,color,marker in [('source','#185872','o'),('batch','#c74b18','x')]:
        bx.plot(primary.index,primary['coverage_'+policy]*100,marker=marker,
                color=color,label='Frozen source threshold' if policy=='source' else 'Unlabeled batch quota')
    bx.set(ylabel='Window coverage (%)',title='Nominal 50% coverage')
    for a in [ax,bx]:
        a.set(xticks=primary.index,xlabel='Held-out participant')
        a.legend(fontsize=8)
    fig.savefig(ROOT/'subject_transfer.png',dpi=180)
    plt.close(fig)
    # Compare source vs quota at the same nominal level within each participant.
    rows=[]
    for metric in ['risk','absolute_gap']:
        v=primary[['risk_source','risk_batch']].to_numpy() if metric=='risk' else abs(
            primary[['coverage_source','coverage_batch']].to_numpy()-.5)
        diff=(v[:,0]-v[:,1]).round(12)
        w,p=exact_wilcoxon_signed_rank(diff)
        rows.append(dict(metric=metric,W=w,p=p,**interval(diff)))
    out=pd.DataFrame(rows)
    out['holm_p']=holm_adjust(out.p)
    out.to_csv(ROOT/'policy_paired.csv',index=False)


def validate(audit,i):
    others=set(range(1,16))-{i}
    scored=[]
    for key,stage in audit.items():
        if key=='policies':
            continue
        train=set(stage['sources'])
        assert train==others-set(stage.get('scored',[]))
        assert not train.intersection(stage.get('scored',[]))
        scored+=stage.get('scored',[])
        val=[]
        for s in stage['splits']:
            assert set(s['train'])==train-set(s['valid']) and set(s['valid'])<=train
            val+=s['valid']
            assert len(set(s['channels']))==32
        assert sorted(val)==sorted(train)
        scores={ast.literal_eval(k):v for k,v in stage['accuracy'].items()}
        for name,grid in GRIDS.items():
            best=max([(c,m,l) for c in CS for m,l in grid],key=scores.get)
            assert tuple(stage['winners'][name])==best
    assert sorted(scored)==sorted(others)


def analysis(cache):
    metrics,choices,frames,coverage=[],[],[],[]
    for i in range(1,16):
        df=pd.read_csv(cache/f'nested_{i}.csv',float_precision='round_trip')
        cohort(df,i,len(GRIDS))
        assert set(df.condition)==set(GRIDS) and not df.duplicated(KEYS+['condition']).any()
        audit=json.loads((cache/f'nested_{i}.json').read_text())
        validate(audit,i)
        assert audit['outer']['channels']==json.loads((cache/f'ablation_{i}.json').read_text())['stable_32']
        base=pd.read_csv(cache/f'ablation_{i}.csv')
        for name,part in df.groupby('condition'):
            cohort(part,i)
            np.testing.assert_array_equal(part[KEYS+['label']],base[KEYS+['label']])
            y=part.label.to_numpy()
            p=part[[f'p{j}' for j in range(4)]].to_numpy()
            z=part[[f'z{j}' for j in range(4)]].to_numpy()
            policy=audit['policies'][name]
            temp=policy['temperature']
            np.testing.assert_allclose(softmax(z/temp,axis=1),p,atol=1e-12)
            c,mode,lam=audit['outer']['winners'][name]
            choices.append(dict(condition=name,subject=i,C=c,mode=mode,
                                regularization=lam if mode in ('coral','covariance_only') else None,
                                temperature=temp,threshold_50=policy['thresholds']['0.5']))
            errors=p.argmax(1)!=y
            u=1-p.max(1)
            for q in Q:
                keep=part[f'accept_{int(q*100)}'].to_numpy()
                np.testing.assert_array_equal(keep,u<=policy['thresholds'][str(q)])
                if name=='joint':
                    for method,flag in [('source',keep),('batch',quota(u,q))]:
                        coverage.append(dict(subject=i,policy=method,nominal=q,coverage=flag.mean(),
                            accepted=int(flag.sum()),errors=int(errors[flag].sum()),
                            risk=errors[flag].mean() if flag.any() else np.nan))
            metrics.append(dict(subject=i,condition=name,**classification(y,p.argmax(1))))
            if name=='joint':
                frames.append(part)
    stats(pd.DataFrame(metrics),'joint','alignment')
    pd.DataFrame(choices).to_csv(ROOT/'choices.csv',index=False)
    cover=pd.DataFrame(coverage)
    plot_transfer(cover,pd.DataFrame(metrics))
    cover.to_csv(ROOT/'coverage_by_subject.csv',index=False)
    rows=[]
    for (method,q),group in cover.groupby(['policy','nominal']):
        rows.append(dict(policy=method,nominal=q,coverage=group.coverage.mean(),
                         min=group.coverage.min(),max=group.coverage.max(),
                         mean_absolute_gap=(group.coverage-q).abs().mean(),
                         risk=group.errors.sum()/group.accepted.sum()))
    pd.DataFrame(rows).to_csv(ROOT/'coverage.csv',index=False)
    uncertainty(pd.concat(frames,ignore_index=True))


def uncertainty(df):
    rows,cal,bins=[],[],[]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.3))
    ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
    for sid,g in [('pooled',df),*df.groupby('subject_id')]:
        y=g.label.to_numpy()
        p=g[[f'p{j}' for j in range(4)]].to_numpy()
        raw=softmax(g[[f'z{j}' for j in range(4)]].to_numpy(),axis=1)
        for label,probs in [('Before',raw),('After',p)]:
            cal.append(dict(subject=sid,stage=label,ece=expected_calibration_error(probs,y),
                            nll=log_loss(y,probs)))
            b=reliability_bins(probs,y)
            bins.append(b.assign(subject=sid,stage=label))
            if sid=='pooled':
                valid=b[b['count']>0]
                ax.plot(valid.mean_confidence,valid.accuracy,'o-',label=label)
        errors=p.argmax(1)!=y
        scores=uncertainty_from_probabilities(p)
        for name in UNCERTAINTY_MEASURES:
            curve,aurc=risk_coverage_curve(errors,scores[name])
            rows.append(dict(subject=sid,measure=name,aurc=aurc,
                             **error_detection_metrics(errors,scores[name])))
            if sid=='pooled':
                draw=curve[curve.coverage>=.01].iloc[::20]
                bx.plot(draw.coverage,draw.risk,label=name.replace('_uncertainty','').replace('_',' '))
        if sid=='pooled':
            bx.axhline(errors.mean(),ls='--',color='gray',label='Expected random risk')
    for axis in (ax,bx):
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    ax.set(xlabel='Mean confidence',ylabel='Fraction correct',title='Temperature scaling • 15 bins')
    bx.set(xlabel='Retained fraction',ylabel='Error rate',title='Pooled risk vs. coverage • 1–100%')
    fig.tight_layout()
    fig.savefig(ROOT/'uncertainty.png',dpi=180)
    plt.close(fig)
    pd.DataFrame(cal).to_csv(ROOT/'calibration.csv',index=False)
    pd.concat(bins).to_csv(ROOT/'reliability_bins.csv',index=False)
    pd.DataFrame(rows).to_csv(ROOT/'uncertainty.csv',index=False)
    sub=pd.DataFrame(rows).query("subject!='pooled'")
    ci=[dict(measure=measure,metric=m,**interval(g[m]))
        for measure,g in sub.groupby('measure') for m in ('auroc','auprc','aurc')]
    pd.DataFrame(ci).to_csv(ROOT/'uncertainty_ci.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('--channels-only',action='store_true')
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    channels(args.cache)
    if not args.channels_only:
        analysis(args.cache)
