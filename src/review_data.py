"""Read-only consistency checks for the team checkpoints and raw feature order."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from src.revision_analysis import validate
from src.revision_experiments import KEYS, grouped_splits, team

OUT = Path('outputs/proposed')
PEOPLE = tuple(range(1,16))


def verified_data(path):
    actual = {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (path/'eeg_feature_smooth').glob('*/*.mat')}
    if len(actual) != 45 or actual != json.loads(Path('paper/feature_hashes.json').read_text()):
        raise ValueError('Expected the 45 study files')
    data = team.load_seed_iv_dataset(data_dir_override=path)
    m = data.metadata
    if data.X.shape != (37575,310) or m.duplicated(KEYS).any() or set(m.subject_id)!=set(PEOPLE):
        raise ValueError('Wrong subject/window structure')
    np.testing.assert_array_equal(data.y, m.label)
    np.testing.assert_array_equal(m.groupby(['subject_id','session_id']).size().unstack(),
                                  np.tile([851,832,822],(15,1)))
    return data


def channels_valid(ch):
    if len(ch)!=32 or len(set(ch))!=32 or not set(ch)<=set(range(62)):
        raise ValueError('Bad channel selection')


def verify_fold(audit, ids, sid):
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    if sid not in PEOPLE or set(ids) != set(PEOPLE)-{sid}:
        raise ValueError('Held-out person or missing source')
    validate(audit,sid)
    stages = [('outer', ids)]
    for i,(tr,va) in enumerate(grouped_splits(ids,3),1):
        key = f'calibration_{i}'
        if sorted(audit[key]['scored']) != sorted(set(ids[va])):
            raise ValueError('Calibration holdout mismatch')
        stages.append((key,ids[tr]))
    for key,people in stages:
        a = audit[key]
        channels_valid(a['channels'])
        if sorted(a['sources'])!=sorted(set(people)):
            raise ValueError('Stage participant mismatch')
        for split,(tr,va) in zip(a['splits'],grouped_splits(people,3),strict=True):
            channels_valid(split['channels'])
            if (sorted(split['train'])!=sorted(set(people[tr])) or
                    sorted(split['valid'])!=sorted(set(people[va]))):
                raise ValueError('Stale or reordered split')


def choices(cache, ids):
    selections = pd.read_csv('outputs/baseline/channel_selections.csv')
    selected = selections.query("condition=='stable_32'").set_index('subject').channels
    plans = {}
    for sid in PEOPLE:
        audit = json.loads((cache/f'nested_{sid}.json').read_text())
        verify_fold(audit, ids[ids!=sid], sid)
        a = audit['outer']
        if a['channels']!=json.loads(selected.loc[sid]):
            raise ValueError('Wrong outer channels')
        plans[sid] = ([s['channels'] for s in a['splits']],a['channels'])
    return plans
