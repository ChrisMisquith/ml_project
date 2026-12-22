"""Paired participant comparisons. No ranking, model selection or tuning here."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.review_data import OUT, PEOPLE
from src.revision_analysis import interval, exact_wilcoxon_signed_rank, holm_adjust


def contrast(wide,ref,test,metric,family):
    diff=(wide[test]-wide[ref]).round(12)
    if list(diff.index)!=list(PEOPLE) or not np.isfinite(diff).all():
        raise ValueError('Incomplete pairs')
    w,p=exact_wilcoxon_signed_rank(diff)
    return dict(family=family,metric=metric,reference=ref,method=test,
                positive=int((diff>0).sum()),negative=int((diff<0).sum()),
                W=w,p=p,**interval(diff))


def gather():
    scores=pd.read_csv(OUT/'accuracy_subjects.csv')
    baseline=pd.read_csv('outputs/baseline/primary_subjects.csv').set_index('subject')
    ref=scores[scores.method=='baseline'].set_index('subject')
    np.testing.assert_allclose(ref.accuracy,baseline.loc[ref.index,'accuracy'])
    if not (scores.windows==2505).all() or len(scores)!=45:
        raise ValueError('Incomplete SVM results')
    cols=['accuracy','balanced','macro_f1']
    frames=[scores[['subject','method']+cols]]
    for file,suffix in [('neural_seeds',''),('neural_person_seeds','_z')]:
        raw=pd.read_csv(OUT/(file+'.csv'))
        if len(raw)!=135 or raw.duplicated(['subject','method','seed']).any():
            raise ValueError('Incomplete seed results')
        g=raw.groupby(['subject','method'])
        if not g.seed.apply(lambda x:set(x)=={31,73,101}).all():
            raise ValueError('Seed mismatch')
        means=g[cols].mean().reset_index()
        means['method']+=suffix
        frames.append(means)
    return pd.concat(frames,ignore_index=True)


def summarize(frame,policies):
    results,tests=[],[]
    for method,group in frame.groupby('method',sort=False):
        for metric in ['accuracy','balanced','macro_f1']:
            results.append(dict(method=method,metric=metric,**interval(group[metric])))
    wide=frame.pivot(index='subject',columns='method',values='accuracy')
    for method in wide.columns:
        if method!='baseline':
            tests.append(contrast(wide,'baseline',method,'accuracy','accuracy'))
    for suffix in ('','_z'):
        for name in ['dann','dan_style_mmd']:
            tests.append(contrast(wide,'source_mlp'+suffix,name+suffix,'accuracy','neural'))
    half=policies[policies.level==.5]
    for metric in ['gap','equal_coverage_risk','ece','nll']:
        w=half.pivot(index='subject',columns='method',values=metric)
        for name in ['baseline','rms_only','person','standardized']:
            if name=='standardized' and metric in ('ece','nll'):
                continue  # identical probabilities to person
            tests.append(contrast(w,'person_rms',name,metric,'confidence'))
    agg=policies.groupby(['subject','method']).gap.mean().unstack()
    for name in agg:
        if name!='person_rms':
            tests.append(contrast(agg,'person_rms',name,'mean_gap_five_levels','confidence'))
    df=pd.DataFrame(tests)
    df['holm_p']=df.groupby('family').p.transform(holm_adjust)
    return pd.DataFrame(results),df


def plot(summary,policies):
    data=summary[summary.metric=='accuracy'].set_index('method')
    labels=['Team SVM','Individual validation','Three-model mean',
            'DAN-style','DANN','MLP','DAN-style + z','DANN + z','MLP + z']
    order=['baseline','individual_validation','top3','dan_style_mmd','dann','source_mlp',
           'dan_style_mmd_z','dann_z','source_mlp_z']
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for j,name in enumerate(order):
        row=data.loc[name]*100
        color=['#19466c','#008274','#b05018'][j//3]
        a.plot([row.low,row.high],[j,j],color=color,lw=2)
        a.scatter(row['mean'],j,color=color,zorder=3)
        a.text(row.high+.6,j,f"{row['mean']:.2f}",va='center',fontsize=9)
    a.set(yticks=range(len(labels)),yticklabels=labels,xlabel='Accuracy (%) with 95% intervals',
          title='Four emotions • all windows',xlim=(20,max(67,100*data.high.max()+6)))
    a.invert_yaxis()
    a.axvline(100*data.loc['baseline','mean'],ls='--',color='#19466c',alpha=.55)
    gap=policies.groupby(['level','method']).gap.mean().unstack()*100
    for key,label,clr,mark in [('baseline','Baseline','#19466c','o'),
            ('person','Individual alignment','#9762af','v'),('rms_only','RMS alone','#b05018','s'),
            ('person_rms','Individual + RMS','#008274','x'),
            ('standardized','Standardized uncertainty','#52575c','D')]:
        b.plot(gap.index*100,gap[key],label=label,color=clr,marker=mark)
    b.set(xticks=gap.index*100,xlabel='Target coverage (%)',ylabel='Mean absolute gap (percentage points)',
          title='How far each person missed the target')
    b.legend(fontsize=8)
    b.set_ylim(bottom=0)
    for ax in [a,b]:
        ax.grid(alpha=.15)
    fig.savefig(OUT/'comparisons.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    frame=gather()
    policies=pd.read_csv(OUT/'threshold_participants.csv')
    summary,paired=summarize(frame,policies)
    frame.to_csv(OUT/'classification_subjects.csv',index=False)
    summary.to_csv(OUT/'classification_ci.csv',index=False)
    paired.to_csv(OUT/'paired.csv',index=False)
    plot(summary,policies)
    print(summary[summary.metric=='accuracy'].round(5).to_string(index=False))
    print(paired[['reference','method','metric','mean','holm_p']].round(5).to_string(index=False))
