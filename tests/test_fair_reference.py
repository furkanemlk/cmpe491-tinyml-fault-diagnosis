import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'novelty'))
from fair_reference_components import WeightedRidge, balanced_weights
from study_components import RidgeHead, LAMBDAS


def test_balanced_weights_give_each_class_half_the_loss():
    y=np.array([0]*17+[1]*3)
    w=balanced_weights(y)
    np.testing.assert_allclose([w[y==c].sum() for c in (0,1)],[10,10])


def test_weighted_ridge_loo_matches_explicit_fixed_weight_refits():
    rng=np.random.default_rng(37)
    x=rng.normal(size=(17,4))
    y=np.array([0]*12+[1]*5)
    fitted=WeightedRidge().fit(x,y)
    h=np.column_stack((x,np.ones(len(x))))
    target=np.eye(2)[y]*2-1
    w=balanced_weights(y)
    for lam,record in zip(LAMBDAS,fitted.selection):
        prediction=[]
        for i in range(len(x)):
            keep=np.arange(len(x))!=i
            beta=np.linalg.solve(h[keep].T@(w[keep,None]*h[keep])+lam*np.eye(h.shape[1]),h[keep].T@(w[keep,None]*target[keep]))
            prediction.append(h[i]@beta)
        prediction=np.asarray(prediction)
        np.testing.assert_allclose(record['loo_balanced_error'],np.average(prediction.argmax(1)!=y,weights=w),atol=1e-12)
        np.testing.assert_allclose(record['loo_balanced_mse'],np.average(np.mean((prediction-target)**2,axis=1),weights=w),atol=1e-10)


def test_balanced_ridge_is_identical_to_original_head():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(20,5))
    y=np.array([0,1]*10)
    old,new=RidgeHead().fit(x,y),WeightedRidge().fit(x,y)
    assert old.lam==new.lam
    np.testing.assert_allclose(old.weights,new.weights,rtol=0,atol=1e-14)
