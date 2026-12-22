"""Optional replay check. Change all labels of each outer participant, one fold at a time."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from src.transfer_scores import SUBJECTS, TEAM, fold


def perturb(x, y, ids, sessions, sid, baseline, cache, tmp):
    altered = y.copy()
    test = ids == sid
    altered[test] = (altered[test]+1) % 4
    np.testing.assert_array_equal(altered[~test], y[~test])
    assert np.all(altered[test] != y[test])
    fold(x, altered, ids, sessions, sid, baseline, tmp)
    # The full set of inputs to decisions() must be bit-for-bit unchanged.
    with np.load(tmp/f'{sid}.npz') as replay, np.load(cache/f'{sid}.npz') as original:
        if set(replay.files) != set(original.files):
            raise ValueError('Changed decision input fields')
        for name in replay.files:
            np.testing.assert_array_equal(replay[name], original[name], err_msg=f'{sid}: {name}')
    return int(test.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('--data', type=Path, default=Path('SEED_IV'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    d = TEAM.load_seed_iv_dataset(data_dir_override=args.data)
    cache = Path('scratch/transfer/full')
    with TemporaryDirectory(dir=cache) as tmp, parallel_config(
            backend='loky', inner_max_num_threads=1, temp_folder=tmp):
        counts = Parallel(n_jobs=args.workers, verbose=10)(
            delayed(perturb)(d.X, d.y, d.metadata.subject_id.to_numpy(),
                             d.metadata.session_id.to_numpy(), sid, args.baseline,
                             cache, Path(tmp)) for sid in sorted(SUBJECTS))
    np.testing.assert_array_equal(counts, [2505]*15)
    print(f'{len(counts)} folds passed. Changed {sum(counts)} held-out labels across replays.')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
