# -*- coding: utf-8 -*-
"""Unit tests for RidgeModel."""

import os
import tempfile

import numpy as np
import pytest

from src.modeling.models.ridge_model import RidgeModel


@pytest.fixture
def synthetic_data():
    """Synthetic linear data, identical fixture pattern to test_lasso_model."""
    rng = np.random.RandomState(42)
    n_samples = 100
    n_features = 3
    X = rng.randn(n_samples, n_features)
    true_coef = np.array([1.5, -2.0, 0.5])
    y = X @ true_coef + rng.randn(n_samples) * 0.1
    return X, y


class TestRidgeModelFit:
    def test_fit_predict_basic(self, synthetic_data):
        X, y = synthetic_data
        model = RidgeModel({"alpha": 1.0})
        model.fit(X, y)
        y_pred = model.predict(X)
        assert len(y_pred) == len(y)
        assert not np.any(np.isnan(y_pred))

    def test_loss_history_is_single_point(self, synthetic_data):
        """Ridge is closed-form — loss_history is one point."""
        X, y = synthetic_data
        model = RidgeModel({"alpha": 1.0})
        model.fit(X, y)
        history = model.get_loss_history()
        assert len(history) == 1
        assert history[0][0] == 1
        assert history[0][1] > 0  # MSE is positive

    def test_alpha_regularisation_strength(self, synthetic_data):
        """Larger alpha → smaller absolute coefficients."""
        X, y = synthetic_data
        model_strong = RidgeModel({"alpha": 100.0})
        model_strong.fit(X, y)
        model_weak = RidgeModel({"alpha": 0.001})
        model_weak.fit(X, y)
        assert np.sum(np.abs(model_strong.model.coef_)) <= \
            np.sum(np.abs(model_weak.model.coef_)) * 1.01


class TestRidgeModelPredict:
    def test_predict_before_fit_raises(self):
        model = RidgeModel()
        X = np.array([[1.0, 2.0, 3.0]])
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(X)

    def test_predict_shape(self, synthetic_data):
        X, y = synthetic_data
        model = RidgeModel()
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == y.shape


class TestRidgeModelPersistence:
    def test_save_load_roundtrip(self, synthetic_data):
        X, y = synthetic_data
        model = RidgeModel({"alpha": 1.0})
        model.fit(X, y)
        y_pred_before = model.predict(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path)
            model2 = RidgeModel()
            model2.load(tmp_path)
            y_pred_after = model2.predict(X)
            np.testing.assert_array_almost_equal(y_pred_before, y_pred_after)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


class TestRidgeModelDefaults:
    def test_default_params_work(self, synthetic_data):
        """Model works with no explicit params."""
        X, y = synthetic_data
        model = RidgeModel()
        model.fit(X, y)
        y_pred = model.predict(X)
        assert not np.any(np.isnan(y_pred))

    def test_default_alpha_is_ten(self):
        """docs/算法实现.md uses alpha=10.0 as the Ridge baseline."""
        model = RidgeModel()
        # constant on the class
        assert RidgeModel.DEFAULT_ALPHA == 10.0
