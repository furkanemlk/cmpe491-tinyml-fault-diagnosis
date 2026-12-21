"""Pure NumPy protocol and head components for the paired novelty study.

No framework dependency, held-out fitting, or test-based variant selection.
"""
from datetime import datetime, timedelta

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler

LAMBDAS = (1e-3, 1e-2, 1e-1, 1., 10., 100.)


class RidgeHead:
    """Float64 ridge with an explicit, regularized intercept and train-only LOO.

    Select by LOO classification error, then squared error, then lambda order.
    Cholesky solves avoid an explicit matrix inverse. No validation/test labels.
    """
    def fit(self, features, labels):
        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        if features.ndim != 2 or len(labels) != len(features) or set(labels) != {0, 1}:
            raise ValueError('Expected finite features and both labeled classes')
        if not np.isfinite(features).all():
            raise ValueError('Non-finite features')
        h = np.column_stack((features, np.ones(len(features))))
        y = np.eye(2)[labels] * 2 - 1
        candidates = []
        self.selection = []
        for lam in LAMBDAS:
            factor = cho_factor(h.T @ h + lam * np.eye(h.shape[1]), lower=True)
            solved = cho_solve(factor, h.T)
            weights = solved @ y
            leverage = np.einsum('ij,ji->i', h, solved)
            denominator = 1 - leverage
            if np.min(denominator) <= 1e-10:
                raise FloatingPointError('Unstable leave-one-out denominator')
            loo_prediction = y - (y - h @ weights) / denominator[:, None]
            error = float(np.mean(loo_prediction.argmax(1) != labels))
            mse = float(np.mean((y - loo_prediction) ** 2))
            self.selection.append(dict(lam=lam, loo_error=error, loo_mse=mse))
            candidates.append(((error, mse, lam), weights))
        key, self.weights = min(candidates, key=lambda candidate: candidate[0])
        self.lam = key[2]
        return self

    def scores(self, features):
        return np.column_stack((features, np.ones(len(features)))) @ self.weights

    def predict(self, features):
        return self.scores(features).argmax(1)


def scaler_record(scaler):
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), n_fit=int(scaler.n_samples_seen_))


def apply_transform(x, record, signed_log=False):
    result = (np.asarray(x) - np.asarray(record['mean'])) / np.asarray(record['scale'])
    return np.sign(result) * np.log1p(np.abs(result)) if signed_log else result


def target_transform(kind, x, training, calibration, source_record):
    if kind == 'source':
        return source_record
    if kind not in ('target', 'srk', 'srk-log'):
        raise ValueError(kind)
    indices = training if kind == 'target' else calibration
    return scaler_record(StandardScaler().fit(x[indices]))


def ims_calibration(data, split):
    times = [datetime.strptime(i.split('/')[2], '%Y.%m.%d.%H.%M.%S') for i in data['target_ids']]
    end = min(times) + timedelta(hours=24)
    # Exclude the WHOLE selected target pool, including unused few-shot train rows.
    # This keeps the original baseline test windows and prevents all overlap.
    excluded = set(sum((split['target_' + group + '_ids'] for group in ('train', 'val', 'test')), []))
    chosen = np.array([i for i, (t, identity) in enumerate(zip(times, data['target_ids']))
                       if t < end and identity not in excluded], dtype=np.int64)
    if len(chosen) < 2 or np.any(data['target_y'][chosen] != 0):
        raise ValueError('The prespecified initial24h reference is not entirely healthy')
    return chosen


def pick_budget(pool, labels, per_class, seed):
    counts = np.bincount(labels[pool], minlength=2)
    if counts.min() < per_class:
        raise ValueError(f'Budget{per_class}/class exceeds pool {counts.tolist()}')
    if np.all(counts == per_class):
        return np.asarray(pool).copy()
    rng = np.random.default_rng(seed + 500)
    return np.concatenate([rng.permutation(pool[labels[pool] == c])[:per_class] for c in (0, 1)])


def block_partition(rows, window=2000, gap=2, calibration_fraction=.1):
    """CWRU: same-record nonoverlap raw blocks, with explicit boundary gaps.

    Source loads0/1; target loads2/3. Source train/val/test=50/20/30 by
    record position. Target first10% reserved (healthy rows are calibration),
    train10–50%, val50–70%, test70–100%. Gaps prevent touching raw intervals.
    """
    groups = {}
    for row in rows:
        groups.setdefault(row['record'], []).append(row)
    output = []
    for record, items in groups.items():
        items = sorted(items, key=lambda r: int(r['id'].split('/')[-1].split(':')[0]))
        n = len(items)
        is_target = items[0]['load'] in (2, 3)
        calibration_end = int(n * calibration_fraction) if is_target else 0
        for i, row in enumerate(items):
            phase = 'unused'
            if is_target and i < calibration_end and row['y'] == 0:
                phase = 'calibration'
            elif calibration_end + (gap if is_target else 0) <= i < int(n * .5) - gap:
                phase = 'train'
            elif int(n * .5) + gap <= i < int(n * .7) - gap:
                phase = 'val'
            elif int(n * .7) + gap <= i:
                phase = 'test'
            output.append({**row, 'phase': phase, 'domain': 'target' if is_target else 'source'})
    return output


def phase_splits(data, domain, seed, caps):
    y = data[domain + '_y']
    phases = data[domain + '_phase']
    rng = np.random.default_rng(seed)
    result = []
    for phase, cap in zip(('train', 'val', 'test'), caps):
        eligible = np.flatnonzero(phases == phase)
        n = min(cap, int(np.bincount(y[eligible], minlength=2).min()))
        if n < 2:
            raise ValueError(f'Insufficient {domain}/{phase} observations')
        result.append(np.concatenate([rng.choice(eligible[y[eligible] == c], n, replace=False) for c in (0, 1)]))
    return tuple(result)
