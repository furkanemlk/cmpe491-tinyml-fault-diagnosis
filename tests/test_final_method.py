import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'novelty'))
from final_method import SHAPES,export_bundle,predict_bundle,load_bundle,normalize
from reference_robustness_components import robust_calibration


def test_export_roundtrip_order_batch_and_no_overwrite(tmp_path):
    rng=np.random.default_rng(22)
    weights=[rng.normal(0,.1,s).astype('float32') for s in SHAPES]
    h=rng.normal(size=(24,10));x=rng.normal(size=(20,10));query=rng.normal(size=(13,10))
    c=robust_calibration(x,h);p=tmp_path/'model.npz'
    export_bundle(p,weights,c,{'seed':22})
    w,m=load_bundle(p)
    for a,b in zip(weights,w):np.testing.assert_array_equal(a,b)
    assert m['calibration']==c and m['calibration_coefficient_bytes']==160
    a=predict_bundle(p,query,128);b=predict_bundle(p,query,1)
    np.testing.assert_allclose(a,b,atol=1e-6,rtol=0)
    np.testing.assert_array_equal(a.argmax(1),b.argmax(1))
    np.testing.assert_allclose(a.sum(1),1,atol=1e-6)
    assert predict_bundle(p,np.empty((0,10))).shape==(0,2)
    with pytest.raises(FileExistsError):export_bundle(p,weights,c,{})
    with pytest.raises(ValueError):predict_bundle(p,np.ones((2,9)))
    with pytest.raises(ValueError):predict_bundle(p,np.ones((2,10)),0)


def test_numeric_failure_is_explicit_not_silent_clipping():
    c=dict(slope=[1.]*10,intercept=[0.]*10)
    with pytest.raises(ValueError):normalize(np.full((2,10),1e100),c)
    with pytest.raises(ValueError):normalize(np.full((2,10),np.nan),c)
    with pytest.raises(ValueError):normalize(np.ones((2,10)),dict(slope=[0.]*10,intercept=[0.]*10))
