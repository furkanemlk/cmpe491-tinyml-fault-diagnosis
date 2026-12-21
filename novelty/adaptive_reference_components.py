"""Training-only adaptive reference normalization and weighted analytic heads.

No TensorFlow dependency. Test/outer-validation data never enter selection APIs.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from fair_reference_components import balanced_weights

ALPHAS=(0.,.25,.5,.75,1.)
LAMBDAS=(.001,.01,.1,1.,10.,100.)


def mixed_moments(labeled,healthy,alpha):
    """Moments of a mixture:alpha labeled distribution+(1-alpha)healthy.

The between-means variance term is essential: averaging standard deviations is
not the variance of a mixture. Endpoints match train-only target/SRK scalers.
"""
    if not 0<=alpha<=1:
        raise ValueError('alpha outside[0,1]')
    labeled,healthy=np.asarray(labeled,dtype='float64'),np.asarray(healthy,dtype='float64')
    if labeled.ndim!=2 or healthy.ndim!=2 or labeled.shape[1]!=healthy.shape[1] or min(len(labeled),len(healthy))<2:
        raise ValueError('Need two finite sample matrices of the same width')
    if not np.isfinite(labeled).all() or not np.isfinite(healthy).all():
        raise ValueError('Non-finite features')
    mt,mh=labeled.mean(0),healthy.mean(0)
    vt,vh=labeled.var(0),healthy.var(0)
    mean=alpha*mt+(1-alpha)*mh
    variance=alpha*vt+(1-alpha)*vh+alpha*(1-alpha)*(mt-mh)**2
    scale=np.sqrt(variance)
    # Same near-constant-feature bound as StandardScaler's float64 estimator.
    n=len(labeled) if alpha==1 else len(healthy) if alpha==0 else len(labeled)+len(healthy)
    eps=np.finfo(np.float64).eps
    constant=variance <= n*eps*variance+(n*mean*eps)**2
    scale[constant]=1.
    return dict(mean=mean.tolist(),scale=scale.tolist(),variance=variance.tolist(),alpha=float(alpha),
                n_labeled=len(labeled),n_healthy=len(healthy))


def transform(x,record,log):
    z=(np.asarray(x)-record['mean'])/record['scale']
    return np.sign(z)*np.log1p(np.abs(z)) if log else z


def ridge_fit(x,y,lam):
    h=np.column_stack((np.asarray(x,dtype='float64'),np.ones(len(x))))
    y=np.asarray(y,dtype=np.int64)
    w=balanced_weights(y)
    target=np.eye(2)[y]*2-1
    gram=h.T@(w[:,None]*h)+lam*np.eye(h.shape[1])
    return cho_solve(cho_factor(gram,lower=True),h.T@(w[:,None]*target))


def ridge_scores(x,weights):
    return np.column_stack((x,np.ones(len(x))))@weights


def selection_key(r):
    return (-round(r['cv_balanced_accuracy'],12),round(r['cv_mse'],12),
            r['representation']!='raw',r['log'],-r['alpha'],-r['lam'])


def refit_reference(labeled,y,healthy,encoder,chosen):
    record=mixed_moments(labeled,healthy,chosen['alpha'])
    z=transform(np.concatenate((labeled,healthy)),record,chosen['log'])
    all_y=np.concatenate((y,np.zeros(len(healthy),dtype=int)))
    features=z if chosen['representation']=='raw' else encoder(z)
    return record,ridge_fit(features,all_y,chosen['lam'])


def select_reference(labeled,y,healthy,encoder,seed,representations=('raw','cnn'),logs=(False,True),criterion='accuracy'):
    """Three-fold selection on labeled TRAIN only; healthy data kept separate.

Calibrators are refit INSIDE each fold. All healthy reference rows train the
classifier with label0, with class-balanced loss. Jointly select alpha,log,
representation and lambda. Final fit uses all labeled training+healthy rows.
"""
    y=np.asarray(y,dtype=np.int64)
    if np.bincount(y,minlength=2).min()<3:
        raise ValueError('Need at least3 labeled observations/class')
    folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(labeled,y))
    selections=[]
    fold_log=[]
    for fit_ids,hold_ids in folds:
        assert not set(fit_ids)&set(hold_ids)
        fold_log.append(dict(fit=fit_ids.tolist(),holdout=hold_ids.tolist()))
    for alpha in ALPHAS:
        for log in logs:
            out={rep:np.zeros((len(y),len(LAMBDAS),2)) for rep in representations}
            for fit_ids,hold_ids in folds:
                record=mixed_moments(labeled[fit_ids],healthy,alpha)
                train_x=np.concatenate((labeled[fit_ids],healthy))
                train_y=np.concatenate((y[fit_ids],np.zeros(len(healthy),dtype=int)))
                train_z,hold_z=transform(train_x,record,log),transform(labeled[hold_ids],record,log)
                for rep in representations:
                    a,b=(train_z,hold_z) if rep=='raw' else (encoder(train_z),encoder(hold_z))
                    for j,lam in enumerate(LAMBDAS):
                        out[rep][hold_ids,j]=ridge_scores(b,ridge_fit(a,train_y,lam))
            for rep in representations:
                for j,lam in enumerate(LAMBDAS):
                    pred=out[rep][:,j]
                    ba=float(balanced_accuracy_score(y,pred.argmax(1)))
                    mse=float(np.mean((pred-(np.eye(2)[y]*2-1))**2))
                    selections.append(dict(alpha=alpha,log=log,representation=rep,lam=lam,cv_balanced_accuracy=ba,cv_mse=mse))
    # Fixed tie rule, no outer-validation/test dependence.
    if criterion=='accuracy':
        key=selection_key
    elif criterion=='mse':
        key=lambda r:(round(r['cv_mse'],12),r['representation']!='raw',-r['lam'],abs(r['alpha']-.5),r['alpha'])
    else:
        raise ValueError('Unknown CV criterion')
    chosen=min(selections,key=key)
    record,weights=refit_reference(labeled,y,healthy,encoder,chosen)
    return dict(chosen=chosen,scaler=record,weights=weights,selection=selections,folds=fold_log)
