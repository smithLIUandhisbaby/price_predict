# -*- coding: utf-8 -*-
"""Unit tests for LassoModel."""

import os
import tempfile

import numpy as np
import pytest

from src.modeling.models.lasso_model import LassoModel


@pytest.fixture
def synthetic_data():
    """Generate synthetic linear data for testing."""
    rng = np.random.RandomState(42)
    n_samples = 100
    n_features = 3
    X = rng.randn(n_samples, n_features)
    true_coef = np.array([1.5, -2.0, 0.5])
    y = X @ true_coef + rng.randn(n_samples) * 0.1
    return X, y


class TestLassoModelFit:
    """Tests for LassoModel.fit()."""

    def test_fit_predict_basic(self, synthetic_data):
        """fit() on synthetic data produces non-NaN predictions."""
        X, y = synthetic_data
        model = LassoModel({"alpha": 0.01, "max_iter": 100})
        model.fit(X, y)
        y_pred = model.predict(X)
        assert len(y_pred) == len(y)
        assert not np.any(np.isnan(y_pred))

    def test_loss_history_populated(self, synthetic_data):
        """fit() populates loss_history with decreasing values."""
        X, y = synthetic_data
        model = LassoModel({"alpha": 0.01, "max_iter": 100, "iter_step": 20})
        model.fit(X, y)
        history = model.get_loss_history()
        assert len(history) > 0
        # Loss should generally decrease
        losses = [h[1] for h in history]
        assert losses[-1] <= losses[0] * 1.1  # allow small noise

    def test_loss_history_epoch_numbers(self, synthetic_data):
        """loss_history epoch numbers are sequential from 1."""
        X, y = synthetic_data
        model = LassoModel({"alpha": 0.01, "max_iter": 50, "iter_step": 25})
        model.fit(X, y)
        history = model.get_loss_history()
        epochs = [h[0] for h in history]
        assert epochs == list(range(1, len(epochs) + 1))

    def test_custom_alpha(self, synthetic_data):
        """Custom alpha parameter is respected."""
        X, y = synthetic_data
        # Large alpha → stronger regularisation → coefficients shrunk more
        model_strong = LassoModel({"alpha": 10.0, "max_iter": 100})
        model_strong.fit(X, y)
        coef_strong = model_strong.model.coef_

        model_weak = LassoModel({"alpha": 0.0001, "max_iter": 100})
        model_weak.fit(X, y)
        coef_weak = model_weak.model.coef_

        # Stronger regularisation should produce smaller absolute coefficients
        assert np.sum(np.abs(coef_strong)) <= np.sum(np.abs(coef_weak)) * 1.01


class TestLassoModelPredict:
    """Tests for LassoModel.predict()."""

    def test_predict_before_fit_raises(self):
        """predict() before fit() raises RuntimeError."""
        model = LassoModel()
        X = np.array([[1.0, 2.0, 3.0]])
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(X)

    def test_predict_shape(self, synthetic_data):
        """predict() returns array with same length as input."""
        X, y = synthetic_data
        model = LassoModel({"max_iter": 100})
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == y.shape


class TestLassoModelPersistence:
    """Tests for LassoModel.save() / load()."""

    def test_save_load_roundtrip(self, synthetic_data):
        """Predictions after save→load match original predictions."""
        X, y = synthetic_data
        model = LassoModel({"alpha": 0.01, "max_iter": 100})
        model.fit(X, y)
        y_pred_before = model.predict(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path)

            model2 = LassoModel()
            model2.load(tmp_path)
            y_pred_after = model2.predict(X)

            np.testing.assert_array_almost_equal(y_pred_before, y_pred_after)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


class TestLassoModelDefaults:
    """Tests for default parameter values."""

    def test_default_params_work(self, synthetic_data):
        """Model works with no explicit params."""
        X, y = synthetic_data
        model = LassoModel()
        model.fit(X, y)
        y_pred = model.predict(X)
        assert not np.any(np.isnan(y_pred))
