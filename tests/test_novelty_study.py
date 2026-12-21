import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'novelty'))
from study_components import RidgeHead, LAMBDAS, block_partition, pick_budget, target_transform


def test_analytic_loo_matches_explicit_leave_one_out():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(12, 4)), np.array([0, 1] * 6)
    head = RidgeHead().fit(x, y)
    h = np.column_stack((x, np.ones(len(x))))
    targets = np.eye(2)[y] * 2 - 1
    for rec in head.selection:
        predictions = []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            w = np.linalg.solve(h[keep].T @ h[keep] + rec['lam'] * np.eye(5), h[keep].T @ targets[keep])
            predictions.append(h[i] @ w)
        predictions = np.array(predictions)
        assert np.isclose(np.mean(predictions.argmax(1) != y), rec['loo_error'])
        assert np.isclose(np.mean((predictions - targets) ** 2), rec['loo_mse'])
    assert head.lam in LAMBDAS and np.isfinite(head.weights).all()


def test_target_scaler_only_uses_actual_labeled_budget_and_srk_only_reference():
    x = np.array([[1., 2.], [3., 4.], [100., 200.], [300., 400.], [1e9, 1e9]])
    tr, cal = np.array([0, 1]), np.array([2, 3])
    target = target_transform('target', x, tr, cal, None)
    srk = target_transform('srk', x, tr, cal, None)
    assert target['mean'] == [2., 3.] and srk['mean'] == [200., 300.]
    assert target['n_fit'] == srk['n_fit'] == 2


def test_raw_block_boundaries_have_gaps_and_calibration_is_separate():
    rows = [dict(record='99.mat', load=2, y=0, id=f'CWRU/99.mat/X099_DE_time/{i*2000}:{(i+1)*2000}') for i in range(250)]
    partitioned = block_partition(rows)
    phases = {phase: [int(r['id'].split('/')[-1].split(':')[0]) for r in partitioned if r['phase'] == phase]
              for phase in ('calibration', 'train', 'val', 'test')}
    for a, b in zip(('calibration', 'train', 'val'), ('train', 'val', 'test')):
        assert max(phases[a]) + 2000 < min(phases[b])


def test_fewshot_selection_does_not_borrow_heldout_rows():
    y = np.array([0] * 30 + [1] * 30)
    pool = np.r_[0:20, 30:50]
    pick = pick_budget(pool, y, 10, 511)
    assert len(pick) == len(set(pick)) == 20 and set(pick) <= set(pool)
    assert np.bincount(y[pick]).tolist() == [10, 10]
