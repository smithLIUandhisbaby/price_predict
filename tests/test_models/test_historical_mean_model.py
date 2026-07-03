# -*- coding: utf-8 -*-
"""Unit tests for HistoricalMeanModel."""

import os
import tempfile

import numpy as np
import pytest

from src.modeling.models.historical_mean_model import HistoricalMeanModel


@pytest.fixture
def periodic_data():
    """Synthetic series with a clear 24-slot daily pattern."""
    rng = np.random.RandomState(42)
    n_slots = 24
    n_days = 10
    n_samples = n_slots * n_days
    pattern = np.linspace(0, 10, n_slots)
    y = np.tile(pattern, n_days) + rng.randn(n_samples) * 0.1
    X = rng.randn(n_samples, 3)
    return X, y, n_slots


class TestHistoricalMeanModelFit:
    def test_fit_predict_basic(self, periodic_data):
        X, y, n_slots = periodic_data
        model = HistoricalMeanModel({"n_slots": n_slots})
        model.fit(X, y)
        y_pred = model.predict(X)
        assert len(y_pred) == len(y)
        assert not np.any(np.isnan(y_pred))

    def test_predicts_per_slot_mean(self, periodic_data):
        """Recover the underlying periodic pattern."""
        X, y, n_slots = periodic_data
        model = HistoricalMeanModel({"n_slots": n_slots})
        model.fit(X, y)
        # First 24 predictions should be approximately the pattern
        pred = model.predict(X[:n_slots])
        truth_pattern = np.linspace(0, 10, n_slots)
        np.testing.assert_allclose(pred, truth_pattern, atol=0.1)

    def test_n_slots_inferred_from_data_length(self):
        """Without explicit n_slots, infer from a divisor of len(y)."""
        rng = np.random.RandomState(0)
        # 96 divides 192 → n_slots=96 should be picked
        y = rng.randn(192)
        X = rng.randn(192, 2)
        model = HistoricalMeanModel()
        model.fit(X, y)
        assert model._n_slots == 96

    def test_loss_history_is_single_point(self, periodic_data):
        X, y, n_slots = periodic_data
        model = HistoricalMeanModel({"n_slots": n_slots})
        model.fit(X, y)
        history = model.get_loss_history()
        assert len(history) == 1
        assert history[0][0] == 1


class TestHistoricalMeanModelPredict:
    def test_predict_before_fit_raises(self):
        model = HistoricalMeanModel()
        X = np.array([[1.0, 2.0, 3.0]])
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(X)

    def test_predict_uses_modulo_slot(self, periodic_data):
        """Predicting on 2× the training length cycles the pattern."""
        X, y, n_slots = periodic_data
        model = HistoricalMeanModel({"n_slots": n_slots})
        model.fit(X, y)
        X_long = np.random.randn(n_slots * 2, X.shape[1])
        pred = model.predict(X_long)
        # First slot repeats at position n_slots
        assert pred[0] == pred[n_slots]


class TestHistoricalMeanModelPersistence:
    def test_save_load_roundtrip(self, periodic_data):
        X, y, n_slots = periodic_data
        model = HistoricalMeanModel({"n_slots": n_slots})
        model.fit(X, y)
        y_pred_before = model.predict(X)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path)
            model2 = HistoricalMeanModel()
            model2.load(tmp_path)
            y_pred_after = model2.predict(X)
            np.testing.assert_array_almost_equal(y_pred_before, y_pred_after)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


class TestHistoricalMeanModelDefaults:
    def test_default_params_work(self, periodic_data):
        X, y, n_slots = periodic_data
        model = HistoricalMeanModel()
        model.fit(X, y)
        y_pred = model.predict(X)
        assert not np.any(np.isnan(y_pred))
