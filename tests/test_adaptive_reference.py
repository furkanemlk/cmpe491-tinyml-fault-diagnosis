import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'novelty'))
from adaptive_reference_components import mixed_moments,transform,select_reference,refit_reference


def test_mixture_endpoints_and_between_mean_variance():
    rng=np.random.default_rng(19)
    labeled=rng.normal(5,2,(20,10))
    healthy=rng.normal(0,.1,(30,10))
    for alpha,x in [(0,healthy),(1,labeled)]:
        record=mixed_moments(labeled,healthy,alpha)
        sc=StandardScaler().fit(x)
        np.testing.assert_allclose(record['mean'],sc.mean_,atol=1e-14)
        np.testing.assert_allclose(record['scale'],sc.scale_,atol=1e-14)
    # alpha=.4 gives actual pooled moments for20/(20+30).
    pooled=StandardScaler().fit(np.concatenate((labeled,healthy)))
    mixed=mixed_moments(labeled,healthy,.4)
    np.testing.assert_allclose(mixed['mean'],pooled.mean_,atol=1e-14)
    np.testing.assert_allclose(mixed['scale'],pooled.scale_,atol=1e-14)


def test_constant_features_are_finite_and_signed_log_is_monotone():
    r=mixed_moments(np.ones((8,10)),np.ones((12,10)),.5)
    np.testing.assert_array_equal(r['scale'],np.ones(10))
    x=np.arange(-10,11,dtype=float)[:,None]*np.ones((1,10))
    z=transform(x,r,True)
    assert np.isfinite(z).all() and np.all(np.diff(z,axis=0)>0)


def test_fold_selection_covers_only_labeled_training_once_and_refits():
    rng=np.random.default_rng(23)
    y=np.array([0,1]*9)
    x=rng.normal(size=(18,10))+y[:,None]
    healthy=rng.normal(size=(15,10))
    encoder=lambda a:a[:,:4]**2
    result=select_reference(x,y,healthy,encoder,29)
    held=[]
    for fold in result['folds']:
        assert not set(fold['fit'])&set(fold['holdout'])
        assert sorted(fold['fit']+fold['holdout'])==list(range(len(x)))
        held.extend(fold['holdout'])
    assert sorted(held)==list(range(len(x)))
    assert len(result['selection'])==120
    scaler,weights=refit_reference(x,y,healthy,encoder,result['chosen'])
    assert scaler==result['scaler']
    np.testing.assert_array_equal(weights,result['weights'])


def test_stable_variant_uses_only_raw_signed_log_and_cv_mse_at_five_shots():
    rng=np.random.default_rng(31)
    y=np.array([0,1]*5)
    x=rng.normal(size=(10,10))+y[:,None]
    healthy=rng.normal(size=(12,10))
    result=select_reference(x,y,healthy,None,37,representations=('raw',),logs=(True,),criterion='mse')
    assert len(result['selection'])==30
    assert all(r['log'] and r['representation']=='raw' for r in result['selection'])
    assert np.isclose(result['chosen']['cv_mse'],min(r['cv_mse'] for r in result['selection']))
