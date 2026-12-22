import numpy as np
from src.revision_analysis import quota, interval

def test_quota_uses_only_scores_keeps_ties_deterministic():
    u = np.array([.8,.1,.1,.1,.2,.3])
    np.testing.assert_array_equal(quota(u,.5),[False,True,True,True,False,False])
    assert quota(np.zeros(2505),.5).sum()==1253
    assert quota(np.arange(2505),1).all()
    np.testing.assert_array_equal(np.flatnonzero(quota(np.zeros(5),.5)),[0,1,2])

def test_participant_interval():
    result=interval(np.ones(15))
    assert result==dict(mean=1.,low=1.,high=1.)
