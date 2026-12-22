"""Small regression checks with generated data. No study outcomes are used for tuning."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from src.review_data import channels_valid, verify_fold
from src.review_accuracy import per_person_scores, fit_fold
from src.review_thresholds import lock, standardize
from src.review_channels import overlap
from src.review_data import grouped_splits
from src.review_recalibrate import subfit
from src.review_thresholds import freeze
from src.review_linear import select, alternatives


def test_guardrails():
    with pytest.raises(ValueError):
        verify_fold({},np.arange(1,16),1)
    with pytest.raises(ValueError):
        channels_valid([0]*32)
    with pytest.raises(ValueError):
        channels_valid(list(range(31))+[62])
    with pytest.raises(ValueError):
        lock(dict(ids=np.arange(1,16),target=1,y=[]),1)
    assert overlap({1,2},{1,2})['adjusted']==1
    assert overlap({1,2},{2,3})['jaccard']==1/3


def test_aligned_validation_batches_are_independent():
    rng=np.random.default_rng(77)
    x=rng.normal(size=(128,310))
    batch=rng.normal(size=(48,310))
    def run():
        return per_person_scores(x,np.arange(128)%4,batch,np.repeat([7,9],24),
                                 list(range(32)),42,[(.001,.01)])[.001,.01]
    with threadpool_limits(limits=1):
        a=run()
        batch[24:]*=5
        b=run()
    np.testing.assert_array_equal(a[:24],b[:24])
    assert not np.allclose(a[24:],b[24:])


def test_target_labels_cannot_change_tuning_or_predictions():
    ids=np.repeat(np.arange(1,16),12)
    rng=np.random.default_rng(11)
    x=rng.normal(size=(len(ids),310))
    y=np.arange(len(ids))%4
    ch=list(range(32))
    def run():
        return fit_fold(x,y,ids,3,([ch]*3,ch),(.001,.1))
    with threadpool_limits(limits=1):
        pred,grid,best=run()
        y[ids==3]=(y[ids==3]+1)%4
        p2,g2,b2=run()
    assert best==b2 and len(best)==3
    np.testing.assert_array_equal(grid,g2)
    for name in pred:
        np.testing.assert_array_equal(pred[name],p2[name])


def test_thresholds_frozen_and_standardization_independent():
    ids=np.repeat(np.arange(1,15),12)
    rng=np.random.default_rng(12)
    z=rng.normal(size=(3,len(ids),4))
    test=rng.normal(size=(3,12,4))
    test[1]=test[0]
    d=dict(ids=ids,target=15,y=np.arange(len(ids))%4,oof=z,outer=test)
    with threadpool_limits(limits=1):
        a=lock(d,15)
        test*=3
        b=lock(d,15)
    assert len(a)==7
    for k in a:
        np.testing.assert_array_equal(a[k][3],b[k][3])
        assert a[k][2]==b[k][2]
    np.testing.assert_allclose(a['rms_only'][0],b['rms_only'][0])
    np.testing.assert_allclose(standardize(np.array([5.,7.,12.,12.]),np.array([1,1,2,2])),
                               [-1,1,0,0])


def test_adaptation_gradient_and_network_isolation():
    torch=pytest.importorskip('torch')
    from src.review_neural import reverse, fit, mmd
    torch.set_num_threads(1)
    h=torch.tensor([1.,2.],requires_grad=True)
    out=reverse(h,.5)
    torch.testing.assert_close(out,h)
    out.sum().backward()
    torch.testing.assert_close(h.grad,torch.full_like(h,-.5))
    z=torch.randn(3,6,5)
    torch.testing.assert_close(mmd(z,z),torch.zeros(3))
    rng=np.random.default_rng(13)
    x=rng.normal(size=(100,310))
    batch=rng.normal(size=(50,310))
    def run():
        return fit(x,np.arange(100)%4,batch,list(range(32)),'cpu',(3,))
    first=run()
    batch[25:]+=5
    second=run()
    np.testing.assert_array_equal(first[0,:3,:25],second[0,:3,:25])


def test_calibration_group_never_controls_its_own_fit():
    ids=np.repeat(np.arange(1,10),12)
    rng=np.random.default_rng(888)
    x=rng.normal(size=(len(ids),310))
    y=np.arange(len(ids))%4
    ch=list(range(32))
    splits=[dict(train=list(set(ids[t])),valid=list(set(ids[v])),channels=ch)
            for t,v in grouped_splits(ids,3)]
    stage=dict(sources=list(range(1,10)),splits=splits,channels=ch)
    held=rng.normal(size=(24,310))
    group=np.repeat([10,11],12)
    with pytest.raises(ValueError):
        subfit(x,y,ids,held,np.repeat([9,10],12),stage,42)
    with threadpool_limits(limits=1):
        a,choice,scores=subfit(x,y,ids,held,group,stage,42)
        held[12:]*=10
        b,choice2,scores2=subfit(x,y,ids,held,group,stage,42)
    assert choice==choice2
    np.testing.assert_array_equal(scores,scores2)
    np.testing.assert_array_equal(a[:12],b[:12])


def test_candidate_uses_its_own_scores_and_labels_only_from_sources():
    ids=np.repeat(np.arange(1,15),12)
    rng=np.random.default_rng(7)
    y=np.arange(len(ids))%4
    z=rng.normal(size=(len(ids),4))
    batch=rng.normal(size=(40,4))
    def run():
        return freeze(ids,y,15,[('person',z,batch,False),('person_rms',z,batch,True)])
    with threadpool_limits(limits=1):
        a=run()
        batch += rng.normal(size=batch.shape)
        b=run()
    assert set(a)=={'person','person_rms','standardized','entropy','margin'}
    for key in a:
        np.testing.assert_array_equal(a[key][3],b[key][3])
        assert a[key][2]==b[key][2]
        np.testing.assert_array_equal(batch.argmax(1),b[key][0].argmax(1))


def test_family_ties_and_nonfinite_scores():
    scores={('svm',.001,.1):.5,('lda',.5,.1):.5,('ridge',.1,.1):.49}
    assert select(scores)[1]=='svm'
    scores[('ridge',.01,.01)]=.6
    assert select(scores)[1]=='ridge'
    scores[('ridge',.01,.01)]=np.nan
    with pytest.raises(ValueError):
        select(scores)


def test_linear_controls_isolate_unlabeled_validation_batches():
    rng=np.random.default_rng(11)
    x=rng.normal(size=(240,310))
    y=np.arange(len(x))%4
    test=rng.normal(size=(80,310))
    configs=[('ridge',.01,.1),('lda',.5,1.)]
    def run():
        return alternatives(x,y,test,np.repeat([8,9],40),list(range(32)),configs)
    with threadpool_limits(limits=1):
        a=run()
        test[40:]*=3
        b=run()
    for key in configs:
        np.testing.assert_array_equal(a[key][:40],b[key][:40])
