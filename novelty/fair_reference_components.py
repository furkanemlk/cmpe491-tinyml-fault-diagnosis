"""Class balancing and weighted analytic Ridge; no test or framework dependency."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from study_components import LAMBDAS


def balanced_weights(y):
    counts=np.bincount(y,minlength=2)
    if counts.min()==0:
        raise ValueError('Both classes required')
    return len(y)/(2*counts[y])


class WeightedRidge:
    """Weighted ridge, training-only analytic LOO with fixed training weights.

LOO removes one observation but holds the full TRAIN-derived class weights
fixed. This is explicitly a fixed-weight LOO criterion, not recomputed-prior LOO.
For balanced data it is identical to the previous unweighted RidgeHead.
"""
    def fit(self,x,y):
        h=np.column_stack((np.asarray(x,dtype=np.float64),np.ones(len(x))))
        target=np.eye(2)[y]*2-1
        weights=balanced_weights(y)
        self.selection=[]
        candidates=[]
        for lam in LAMBDAS:
            factor=cho_factor(h.T@(weights[:,None]*h)+lam*np.eye(h.shape[1]),lower=True)
            solved=cho_solve(factor,h.T*weights)
            beta=solved@target
            leverage=np.einsum('ij,ji->i',h,solved)
            assert np.min(1-leverage)>1e-10
            loo=target-(target-h@beta)/(1-leverage[:,None])
            error=float(np.average(loo.argmax(1)!=y,weights=weights))
            mse=float(np.average(np.mean((target-loo)**2,axis=1),weights=weights))
            self.selection.append(dict(lam=lam,loo_balanced_error=error,loo_balanced_mse=mse))
            candidates.append(((error,mse,lam),beta))
        key,self.weights=min(candidates,key=lambda r:r[0])
        self.lam=key[2]
        return self

    def scores(self,x):
        return np.column_stack((x,np.ones(len(x))))@self.weights


