# -*- coding: utf-8 -*-
"""Unit tests for RandomForestModel."""

import os
import tempfile

import numpy as np
import pytest

from src.modeling.models.random_forest_model import RandomForestModel


@pytest.fixture
def synthetic_data():
    rng = np.random.RandomState(42)
    n_samples = 200
    n_features = 4
    X = rng.randn(n_samples, n_features)
    y = (X[:, 0] ** 2) + np.sin(X[:, 1]) + 0.5 * X[:, 2] + rng.randn(n_samples) * 0.1
    return X, y


class TestRandomForestModelFit:
    def test_fit_predict_basic(self, synthetic_data):
        X, y = synthetic_data
        model = RandomForestModel({"n_estimators": 30, "max_depth": 5})
        model.fit(X, y)
        y_pred = model.predict(X)
        assert len(y_pred) == len(y)
        assert not np.any(np.isnan(y_pred))

    def test_loss_history_is_single_point(self, synthetic_data):
        """Bagging has no iteration — loss history is one OOB MSE point."""
        X, y = synthetic_data
        model = RandomForestModel({"n_estimators": 30, "max_depth": 5})
        model.fit(X, y)
        history = model.get_loss_history()
        assert len(history) == 1
        assert history[0][0] == 1
        assert history[0][1] > 0

    def test_oob_loss_is_higher_than_in_sample(self, synthetic_data):
        """Sanity: OOB MSE should be greater than in-sample MSE — that's
        what makes it a useful, unbiased proxy for generalisation error.
        """
        X, y = synthetic_data
        model = RandomForestModel({"n_estimators": 50, "max_depth": 8})
        model.fit(X, y)
        oob_mse = model.get_loss_history()[0][1]
        in_sample_mse = float(np.mean((model.predict(X) - y) ** 2))
        # OOB ≥ in-sample (give some tolerance for tiny datasets)
        assert oob_mse >= in_sample_mse * 0.9


class TestRandomForestModelPredict:
    def test_predict_before_fit_raises(self):
        model = RandomForestModel()
        X = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(X)

    def test_predict_shape(self, synthetic_data):
        X, y = synthetic_data
        model = RandomForestModel({"n_estimators": 20})
        model.fit(X, y)
        y_pred = model.predict(X)
        assert y_pred.shape == y.shape


class TestRandomForestModelPersistence:
    def test_save_load_roundtrip(self, synthetic_data):
        X, y = synthetic_data
        model = RandomForestModel({"n_estimators": 20})
        model.fit(X, y)
        y_pred_before = model.predict(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path)
            model2 = RandomForestModel()
            model2.load(tmp_path)
            y_pred_after = model2.predict(X)
            np.testing.assert_array_almost_equal(y_pred_before, y_pred_after)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


class TestRandomForestModelDefaults:
    def test_default_params_work(self, synthetic_data):
        X, y = synthetic_data
        model = RandomForestModel()
        model.fit(X, y)
        y_pred = model.predict(X)
        assert not np.any(np.isnan(y_pred))

    def test_default_n_estimators_is_100(self):
        assert RandomForestModel.DEFAULT_N_ESTIMATORS == 100
