# -*- coding: utf-8 -*-
"""Unit tests for LightGBMModel."""

import os
import tempfile

import numpy as np
import pytest

from src.modeling.models.lightgbm_model import LightGBMModel


@pytest.fixture
def synthetic_data():
    rng = np.random.RandomState(42)
    n_samples = 200
    n_features = 4
    X = rng.randn(n_samples, n_features)
    # Non-linear target so LightGBM has something interesting to learn
    y = (X[:, 0] ** 2) + np.sin(X[:, 1]) + 0.5 * X[:, 2] + rng.randn(n_samples) * 0.1
    return X, y


class TestLightGBMModelFit:
    def test_fit_predict_basic(self, synthetic_data):
        X, y = synthetic_data
        model = LightGBMModel({"n_estimators": 50, "iter_step": 25})
        model.fit(X, y)
        y_pred = model.predict(X)
        assert len(y_pred) == len(y)
        assert not np.any(np.isnan(y_pred))

    def test_loss_history_populated_with_iter_step(self, synthetic_data):
        """Loss curve has one entry per `iter_step` segment."""
        X, y = synthetic_data
        model = LightGBMModel({"n_estimators": 100, "iter_step": 25})
        model.fit(X, y)
        history = model.get_loss_history()
        # 100 / 25 = 4 segments
        assert len(history) == 4

    def test_loss_history_generally_decreases(self, synthetic_data):
        """As more trees are added, in-sample MSE shouldn't grow."""
        X, y = synthetic_data
        model = LightGBMModel({"n_estimators": 80, "iter_step": 10})
        model.fit(X, y)
        losses = [h[1] for h in model.get_loss_history()]
        # Allow small wiggles; just check overall trend
        assert losses[-1] <= losses[0]

    def test_loss_history_epoch_numbers(self, synthetic_data):
        X, y = synthetic_data
        model = LightGBMModel({"n_estimators": 60, "iter_step": 20})
        model.fit(X, y)
        epochs = [h[0] for h in model.get_loss_history()]
        assert epochs == list(range(1, len(epochs) + 1))


class TestLightGBMModelPredict:
    def test_predict_before_fit_raises(self):
        model = LightGBMModel()
        X = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(X)

    def test_predict_shape(self, synthetic_data):
        X, y = synthetic_data
        model = LightGBMModel({"n_estimators": 30, "iter_step": 30})
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == y.shape


class TestLightGBMModelPersistence:
    def test_save_load_roundtrip(self, synthetic_data):
        X, y = synthetic_data
        model = LightGBMModel({"n_estimators": 50, "iter_step": 25})
        model.fit(X, y)
        y_pred_before = model.predict(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path)
            model2 = LightGBMModel()
            model2.load(tmp_path)
            y_pred_after = model2.predict(X)
            np.testing.assert_array_almost_equal(y_pred_before, y_pred_after)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


class TestLightGBMModelDefaults:
    def test_default_params_work(self, synthetic_data):
        X, y = synthetic_data
        model = LightGBMModel()
        model.fit(X, y)
        y_pred = model.predict(X)
        assert not np.any(np.isnan(y_pred))

    def test_default_n_estimators_is_200(self):
        assert LightGBMModel.DEFAULT_N_ESTIMATORS == 200
