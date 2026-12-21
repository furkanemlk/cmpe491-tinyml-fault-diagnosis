import sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'novelty'))
from bias_reference_components import fit_calibration, calibrated


def test_alignment_reproduces_source_healthy_input_moments():
    rng=np.random.default_rng(101)
    source=rng.normal(-1, .3, (42,10))
    target=rng.normal(4, 2, (60,10))
    labeled=rng.normal(7, 3, (20,10))
    record=fit_calibration('aligned', labeled, target, source)
    z=calibrated(target, record)
    np.testing.assert_allclose(z.mean(axis=0), source.mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(z.std(axis=0), source.std(axis=0), atol=1e-6)
    assert record['inference_float32_bytes']==80


def test_target_and_pooled_controls_match_standard_scaler():
    rng=np.random.default_rng(103)
    x=rng.normal(size=(20,10)); h=rng.normal(size=(30,10)); s=rng.normal(size=(12,10))
    for kind, pool in [('target',x),('pooled',np.concatenate((x,h))),('healthy',h)]:
        np.testing.assert_allclose(calibrated(x,fit_calibration(kind,x,h,s)),
            StandardScaler().fit(pool).transform(x).astype('float32'), atol=1e-6)


def test_healthy_alignment_does_not_fit_labeled_faults_and_handles_constants():
    x=np.arange(60).reshape(6,10).astype(float); h=np.ones((8,10)); s=np.ones((5,10))*2
    first=fit_calibration('aligned', x, h, s)
    second=fit_calibration('aligned', x+1e6, h, s)
    assert first==second
    assert np.isfinite(calibrated(x, first)).all()
    np.testing.assert_array_equal(calibrated(h,first), s[:1].repeat(len(h),axis=0))
