"""Healthy covariance and anomaly/direction heads with TRAIN-only selection.

These are exploratory combinations of established statistical methods, not a
claim of a new algorithm. No feature identities or label thresholds are used.
"""
import numpy as np
from scipy.special import expit
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

METHODS = ('target_log_svm', 'pooled_log_svm', 'healthy_log_svm',
           'whiten_log_svm', 'healthy_radius_logistic',
           'healthy_direction_radius_logistic', 'healthy_quadratic_logistic',
           'healthy_diag_logistic', 'whiten_linear_logistic')
CS = (.1, 1., 10., 100.)
GAMMA_FACTORS = (.1, 1., 10.)


def checked(x, y, healthy):
    x, healthy = np.asarray(x, dtype='float64'), np.asarray(healthy, dtype='float64')
    y = np.asarray(y, dtype='int64')
    if (x.ndim != 2 or healthy.ndim != 2 or x.shape[1] != healthy.shape[1]
            or len(y) != len(x) or x.shape[1] == 0 or len(healthy) < 2
            or not np.isfinite(x).all() or not np.isfinite(healthy).all()
            or set(y.tolist()) != {0, 1} or np.bincount(y).min() < 2):
        raise ValueError('Finite matching features, two healthy references and >=2 labels/class required')
    return x, y, healthy


class FeatureMap:
    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method

    def base(self, x):
        z = self.scaler.transform(np.asarray(x, dtype='float64'))
        return np.sign(z) * np.log1p(np.abs(z))

    def whiten(self, x):
        return (self.base(x) - self.center) @ self.whitening

    def raw_features(self, x):
        if self.method == 'healthy_diag_logistic':
            return self.base(x)
        z = self.whiten(x)
        if self.method == 'whiten_linear_logistic':
            return z
        radius = np.log1p(np.mean(z*z, axis=1))[:, None]
        if self.method == 'healthy_radius_logistic':
            return radius
        if self.method == 'healthy_direction_radius_logistic':
            return np.column_stack((z @ self.direction, radius[:, 0]))
        return np.column_stack((z, radius[:, 0]))

    def fit(self, x, y, healthy):
        scope = x if self.method.startswith('target') else np.concatenate((x, healthy)) if self.method.startswith('pooled') else healthy
        self.scaler = StandardScaler().fit(scope)
        self.center, self.whitening, self.direction = None, None, None
        needs_covariance = self.method.startswith('whiten') or (self.method.endswith('logistic') and self.method != 'healthy_diag_logistic')
        if needs_covariance:
            # Estimate correlation AFTER diagonal scaling and signed-log.
            zh = self.base(healthy)
            self.center = zh.mean(axis=0)
            if np.max(np.abs(zh-self.center)) < 1e-14:
                covariance, self.shrinkage = np.eye(x.shape[1]), 1.
            else:
                lw = LedoitWolf().fit(zh)
                covariance, self.shrinkage = lw.covariance_, float(lw.shrinkage_)
            values, vectors = np.linalg.eigh(covariance)
            floor = max(float(np.trace(covariance)/x.shape[1])*1e-6, 1e-10)
            self.whitening = (vectors * (1/np.sqrt(np.maximum(values, floor)))) @ vectors.T
            # Class direction is learned only from this fold's fit labels.
            direction = self.whiten(x[y == 1]).mean(axis=0) - self.whiten(np.concatenate((x[y == 0], healthy))).mean(axis=0)
            self.direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        if self.method.endswith('logistic'):
            training = np.concatenate((x, healthy))
            self.output_scaler = StandardScaler().fit(self.raw_features(training))
        return self

    def transform(self, x):
        if self.method.endswith('logistic'):
            return self.output_scaler.transform(self.raw_features(x))
        return self.whiten(x) if self.method.startswith('whiten') else self.base(x)


def parameter_grid(method, dimension):
    if method.endswith('svm'):
        return [dict(C=c, gamma=factor/dimension) for c in CS for factor in GAMMA_FACTORS]
    return [dict(C=c) for c in CS]


def fit_classifier(method, params, z, y):
    if method.endswith('svm'):
        classifier = SVC(kernel='rbf', class_weight='balanced',
                         cache_size=64, tol=1e-5, **params)
    else:
        classifier = LogisticRegression(class_weight='balanced', solver='lbfgs',
                                        max_iter=2000, tol=1e-8, **params)
    return classifier.fit(z, y)


class StructuredReferenceClassifier:
    def __init__(self, method, seed=0):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.seed = method, seed

    def fit(self, x, y, healthy):
        x, y, healthy = checked(x, y, healthy)
        cv = StratifiedKFold(n_splits=min(3, int(np.bincount(y).min())),
                             shuffle=True, random_state=self.seed)
        self.folds, prepared = [], []
        for fit, holdout in cv.split(x, y):
            mapping = FeatureMap(self.method).fit(x[fit], y[fit], healthy)
            train = np.concatenate((x[fit], healthy)) if not self.method.startswith('target') else x[fit]
            labels = np.concatenate((y[fit], np.zeros(len(healthy), dtype='int64'))) if not self.method.startswith('target') else y[fit]
            prepared.append((holdout, mapping.transform(train), labels, mapping.transform(x[holdout])))
            self.folds.append(dict(fit=fit.tolist(), holdout=holdout.tolist()))
        self.selection = []
        for index, params in enumerate(parameter_grid(self.method, x.shape[1])):
            margins = np.empty(len(y))
            for holdout, train, labels, held in prepared:
                classifier = fit_classifier(self.method, params, train, labels)
                margins[holdout] = classifier.decision_function(held)
            error = float(np.mean([np.mean((margins[y == c] >= 0) != c) for c in (0, 1)]))
            brier = float(np.mean([np.mean((expit(margins[y == c])-c)**2) for c in (0, 1)]))
            self.selection.append(dict(params=params, cv_balanced_error=error,
                                       cv_balanced_brier=brier, index=index))
        self.chosen = min(self.selection, key=lambda r: (round(r['cv_balanced_error'], 12),
                                                         r['cv_balanced_brier'], r['index']))
        self.mapping = FeatureMap(self.method).fit(x, y, healthy)
        train = np.concatenate((x, healthy)) if not self.method.startswith('target') else x
        labels = np.concatenate((y, np.zeros(len(healthy), dtype='int64'))) if not self.method.startswith('target') else y
        self.classifier = fit_classifier(self.method, self.chosen['params'], self.mapping.transform(train), labels)
        return self

    def decision_function(self, x):
        return self.classifier.decision_function(self.mapping.transform(x))

    def predict_proba(self, x):
        # A deterministic sigmoid margin for SVM; NOT calibrated probabilities.
        p = expit(self.decision_function(x))
        return np.column_stack((1-p, p))

    def predict(self, x):
        return (self.decision_function(x) >= 0).astype('int64')
