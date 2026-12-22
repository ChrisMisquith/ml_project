"""Synthetic regression checks only. No performance claims."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src import revision_experiments as rev

def test_joint_matches_original_and_target_labels_are_unused(tmp_path):
    team = rev.team
    rng = np.random.default_rng(123)
    x = rng.normal(size=(15*12,310)).astype('float32')
    y = np.arange(len(x)) % 4
    meta = pd.DataFrame({'subject_id':np.repeat(np.arange(1,16),12),'session_id':1})
    dataset = SimpleNamespace(X=x,y=y,metadata=meta,channels=list(map(str,range(62))))
    split = list(team.get_loso_splits(meta))[1]
    _,target,tr,te = split
    with threadpool_limits(limits=1), patch.object(team,'load_seed_iv_dataset',return_value=dataset), \
         patch.object(team,'get_loso_splits',return_value=[split]):
        old = team.run_corrected_nested_loso(output_dir=tmp_path/'original',
              regularization_values=rev.LAMS,coverage_thresholds=rev.Q)
        y[te] = (y[te]+1)%4
        new,audit = rev.nested(x[tr],y[tr],meta.iloc[tr].reset_index(drop=True),x[te],target)
        ch = audit['outer']['channels']
        for cfg,logits in rev.scores(x[tr],y[tr],x[te],ch,44,
                     {(.001,mode,lam) for grid in rev.GRIDS.values() for mode,lam in grid}):
            cols=team._physical_feature_builder(ch)
            ref=team.coral_decision_scores(x[tr][:,cols],y[tr],x[te][:,cols],
                {'C':cfg[0],'coral_lambda':cfg[2]},seed=44,adaptation_mode=cfg[1])
            np.testing.assert_allclose(logits,ref,atol=1e-10)
    joint = new.query("condition=='joint'")
    pred = old['predictions']
    for i in range(4):
        np.testing.assert_allclose(joint[f'z{i}'],pred[f'decision_score_class_{i}'],atol=1e-10)
        np.testing.assert_allclose(joint[f'p{i}'],pred[f'probability_class_{i}'],atol=1e-9)
    for q in rev.Q:
        pct=int(100*q)
        np.testing.assert_array_equal(joint[f'accept_{pct}'],pred[f'accepted_at_{pct}pct_training_threshold'])
    assert target not in audit['outer']['sources']
    assert len(audit['outer']['sources'])==14
    assert ','.join(map(str,ch))==old['channel_selections'].iloc[0].selected_channels
