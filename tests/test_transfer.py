"""Synthetic invariance tests, independent of SEED-IV and saved run outputs."""
from copy import deepcopy

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src.transfer import decisions, normalize, risk_limit
from src.transfer_scores import check_stage, replay


@pytest.fixture
def scores():
    rng = np.random.default_rng(15)
    labels = np.tile(np.arange(4), 14*6)
    oof = rng.normal(size=(3,len(labels),4)) + np.eye(4)[labels]
    outer = rng.normal(size=(3,24,4))
    outer[1] = outer[0]
    return dict(ids=np.repeat(np.arange(1,15),24), target=15, y=labels,
                sessions=np.tile(np.repeat([1,2,3],8),14), test_sessions=np.repeat([1,2,3],8),
                oof=oof, outer=outer)


@pytest.fixture(autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield


def test_overlap_rejected(scores):
    with pytest.raises(ValueError):
        check_stage({'sources':[1,2]}, [1,2], [2])
    scores['ids'][0] = 15
    with pytest.raises(ValueError):
        decisions(scores)


def test_frozen_policies_do_not_learn_from_target_logits(scores):
    before = decisions(scores)
    scores['outer'] *= 2.
    after = decisions(scores)
    for k, d in before.items():
        assert d.temperature == after[k].temperature
        if not k.endswith('_quota') and k != 'session_warmup':
            assert d.threshold == after[k].threshold
    np.testing.assert_allclose(before['person_rms'].probabilities,after['person_rms'].probabilities)
    for method in ['person','person_rms']:
        np.testing.assert_array_equal(before[method].probabilities.argmax(1),
                                      scores['outer'][0].argmax(1))
    assert before['person_quota'].keep.sum() == 12


def test_session_three_does_not_affect_earlier_decisions(scores):
    after = deepcopy(scores)
    after['outer'][2,16:] += [30.,0.,0.,0.]
    a, b = decisions(scores), decisions(after)
    for name, n in [('session_source',8),('session_warmup',8),
                    ('single_session',16),('single_session_rms',16)]:
        assert a[name].threshold == b[name].threshold
        np.testing.assert_array_equal(a[name].keep[:n],b[name].keep[:n])
        np.testing.assert_array_equal(a[name].probabilities[:n],b[name].probabilities[:n])


def test_alignment_ignores_other_people_and_later_sessions():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(80,310))
    y = np.tile(np.arange(4),20)
    batch = rng.normal(size=(48,310))
    people = np.repeat([3,4],24)
    sessions = np.tile(np.repeat([1,2,3],8),2)
    stage = dict(channels=list(range(32)), winners={'joint':(.001,'coral',.1)})
    def run():
        return replay(x,y,batch,people,sessions,stage,42)
    pooled, person, separated = run()
    batch[24:] += 10
    changed = run()
    assert not np.allclose(pooled[:24],changed[0][:24])
    np.testing.assert_array_equal(person[:24],changed[1][:24])
    batch[16:24] -= 5
    np.testing.assert_array_equal(separated[:16],run()[2][:16])


def test_rms_by_person_and_zero_spread():
    z = np.array([[1.,2.,3.,4.],[0.,0.,0.,0.]])
    out = normalize(z, np.array([1,2]))
    assert np.isclose((out[0]**2).mean(),1)
    assert (out[1]==0).all()


def test_error_target_handles_ties_and_no_feasible_cutoff():
    u = np.array([.1,.2,.2,.4])
    assert risk_limit(u,np.array([0,0,1,1]),.30) == .1
    assert risk_limit(u,np.array([0,0,1,1]),.35) == .2
    assert risk_limit(u,np.ones(4),.35) < 0
