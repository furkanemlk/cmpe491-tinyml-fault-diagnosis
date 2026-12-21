import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'novelty'))
from reference_robustness_components import episode, robust_calibration
from bias_reference_components import calibrated


def test_transform_is_batch_independent_and_handles_degenerate_features():
    h = np.c_[np.arange(12.), np.ones(12), np.zeros(12)]
    x = np.c_[np.arange(10.), np.ones(10), np.arange(10.)]
    c = robust_calibration(x, h)
    assert c['fallback_level'] == [0, 4, 3]
    query = np.array([[100., 1., 7.], [-20., 1., 3.]])
    np.testing.assert_array_equal(calibrated(query, c), np.vstack([calibrated(r[None], c) for r in query]))
    assert np.isfinite(calibrated(query, c)).all()


def test_outliers_do_not_arbitrarily_move_robust_center_or_scale():
    h = np.arange(24., dtype=float)[:, None]; x = h.copy()
    h[-2:] = 1e9
    c = robust_calibration(x, h)
    assert c['center'][0] == 11.5 and c['scale'][0] < 20
    with pytest.raises(ValueError): robust_calibration(x, np.full((4, 1), np.nan))


def test_contaminants_disjoint_and_small_references_nested():
    d = {}
    for key, size in [('healthy',24),('adapt_healthy',60),('adapt_fault',60)]:
        d[key+'_x'] = np.arange(size*10).reshape(size,10).astype(float)
        d[key+'_ids'] = np.array([f'{key}/{i}' for i in range(size)])
    e6 = episode(d,711,6,0); e12 = episode(d,711,12,0)
    e24 = episode(d,711,24,6)
    assert set(e6[4]) <= set(e12[4])
    assert e24[5].sum() == 6
    assert not set(e24[2]) & set(e24[4])
    assert set(e24[4]) <= set(d['healthy_ids']) | set(d['adapt_fault_ids'])
    np.testing.assert_array_equal(e6[0],e24[0])
