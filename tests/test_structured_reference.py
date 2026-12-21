import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'novelty'))
from structured_reference_components import (METHODS, FeatureMap,
                                             StructuredReferenceClassifier)


@pytest.mark.parametrize('method', METHODS)
def test_small_correlated_and_constant_columns_are_finite_and_reloadable(method, tmp_path):
    rng = np.random.default_rng(47)
    h = rng.normal(size=(14, 10)); h[:, 1] = h[:, 0]; h[:, -1] = 3
    y = np.repeat([0, 1], 2)
    x = rng.normal(size=(4, 10)) + y[:, None]*2
    x[:, -1] = 3
    fitted = StructuredReferenceClassifier(method, 49).fit(x, y, h)
    test = rng.normal(size=(6, 10)); test[:, -1] = 3
    proba = fitted.predict_proba(test)
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    # Each test observation is independent of other test observations.
    np.testing.assert_allclose(proba, np.concatenate([fitted.predict_proba(t[None, :]) for t in test]), atol=1e-12)
    joblib.dump(fitted, tmp_path/'head.joblib')
    np.testing.assert_array_equal(joblib.load(tmp_path/'head.joblib').predict(test), fitted.predict(test))
    assert sorted(sum((f['holdout'] for f in fitted.folds), [])) == list(range(len(x)))


def test_fold_preprocessing_excludes_held_labels_and_examples():
    rng = np.random.default_rng(53)
    y = np.repeat([0, 1], 5); x = rng.normal(size=(10, 10)); h = rng.normal(size=(16, 10))
    fitted = StructuredReferenceClassifier('healthy_direction_radius_logistic', 59).fit(x, y, h)
    for fold in fitted.folds:
        train, held = np.asarray(fold['fit']), np.asarray(fold['holdout'])
        assert not set(train)&set(held)
        first = FeatureMap(fitted.method).fit(x[train], y[train], h)
        changed = x.copy(); changed[held] += 1e6
        second = FeatureMap(fitted.method).fit(changed[train], y[train], h)
        np.testing.assert_array_equal(first.direction, second.direction)
        np.testing.assert_allclose(first.scaler.mean_, h.mean(axis=0), atol=1e-14)


def test_entirely_constant_healthy_covariance_and_input_validation():
    h = np.ones((4, 10)); x = np.ones((4, 10)); x[2:] += 1
    y = np.array([0, 0, 1, 1])
    fitted = StructuredReferenceClassifier('whiten_log_svm').fit(x, y, h)
    assert np.isfinite(fitted.predict_proba(x)).all()
    with pytest.raises(ValueError):
        fitted.fit(x[:3], y[:3], h)
