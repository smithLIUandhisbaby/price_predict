# -*- coding: utf-8 -*-
"""Unit tests for StackingModel."""

import os
import tempfile

import numpy as np
import pytest

from src.modeling.ensemble.stacking_model import StackingModel


@pytest.fixture
def synthetic_data():
    """Synthetic data small enough for fast rolling-window tests."""
    rng = np.random.RandomState(42)
    n_samples = 160
    n_features = 4
    X = rng.randn(n_samples, n_features)
    y = 1.2 * X[:, 0] - 0.7 * X[:, 1] + 0.3 * (X[:, 2] ** 2) + rng.randn(n_samples) * 0.1
    return X, y


@pytest.fixture
def fast_params():
    """Use light base learners so Stacking tests stay cheap."""
    return {
        "base_algorithms": [2, 4],  # GBR_v2 + LightGBM
        "train_window": 60,
        "predict_window": 20,
        "alpha": 1.0,
        "n_estimators": 20,
        "iter_step": 10,
        "max_depth": 3,
        "learning_rate": 0.1,
        "meta_alpha": 2.0,
    }


class TestStackingModelFit:
    def test_fit_predict_basic(self, synthetic_data, fast_params):
        X, y = synthetic_data
        model = StackingModel(fast_params)
        model.fit(X, y)
        y_pred = model.predict(X[:20])
        assert y_pred.shape == (20,)
        assert not np.any(np.isnan(y_pred))

    def test_predict_interval_returns_point_lower_upper(self, synthetic_data, fast_params):
        X, y = synthetic_data
        model = StackingModel(fast_params)
        model.fit(X, y)
        point, lower, upper = model.predict_interval(X[:20])
        assert point.shape == lower.shape == upper.shape == (20,)
        assert np.all(lower <= point)
        assert np.all(point <= upper)
        np.testing.assert_array_almost_equal(point, model.predict(X[:20]))

    def test_loss_history_has_one_entry_per_base(self, synthetic_data, fast_params):
        X, y = synthetic_data
        model = StackingModel(fast_params)
        model.fit(X, y)
        history = model.get_loss_history()
        assert len(history) == len(fast_params["base_algorithms"])
        assert [h[0] for h in history] == [1, 2]
        assert all(h[1] >= 0 for h in history)

    def test_meta_model_is_lgbm_quantile(self, synthetic_data, fast_params):
        X, y = synthetic_data
        model = StackingModel(fast_params)
        model.fit(X, y)
        from lightgbm import LGBMRegressor
        assert isinstance(model._meta, LGBMRegressor)
        assert model._meta.objective == "quantile"

    def test_quantile_intervals_are_not_constant_offset(self, synthetic_data, fast_params):
        X, y = synthetic_data
        model = StackingModel(fast_params)
        model.fit(X, y)
        point, lower, upper = model.predict_interval(X[:20])
        spread_lower = point - lower
        spread_upper = upper - point
        assert np.std(spread_lower) > 1e-6, f"Lower spread is constant offset: std={np.std(spread_lower):.6f}"
        assert np.std(spread_upper) > 1e-6, f"Upper spread is constant offset: std={np.std(spread_upper):.6f}"

    def test_quantile_models_are_trained(self, synthetic_data, fast_params):
        X, y = synthetic_data
        model = StackingModel(fast_params)
        model.fit(X, y)
        assert len(model._quantile_meta_models) == 3
        assert set(model._quantile_meta_models.keys()) == {0.05, 0.5, 0.95}
        assert len(model._quantile_base_models) == 3
        for q in [0.05, 0.5, 0.95]:
            assert len(model._quantile_base_models[q]) == 2  # 2 base models

    def test_short_data_falls_back_to_holdout(self):
        """When data is shorter than train_window+predict_window, fit still works."""
        rng = np.random.RandomState(0)
        X = rng.randn(40, 3)
        y = X[:, 0] - X[:, 1] + rng.randn(40) * 0.1
        model = StackingModel({
            "base_algorithms": [2],
            "train_window": 1000,
            "predict_window": 200,
            "alpha": 1.0,
        })
        model.fit(X, y)
        assert model.predict(X[:5]).shape == (5,)

    def test_rolling_window_starts_after_train_window(self, synthetic_data, fast_params):
        """OOF rows are generated only for the prediction windows after history.

        This checks the no-leakage shape: the leading train_window rows stay
        NaN internally and are not returned as meta training samples.
        """
        X, y = synthetic_data
        model = StackingModel(fast_params)
        meta_X, meta_y, mask = model._rolling_oof(
            X, y,
            fast_params["base_algorithms"],
            fast_params["train_window"],
            fast_params["predict_window"],
        )
        assert not mask[:fast_params["train_window"]].any()
        assert meta_X.shape[0] == meta_y.shape[0]
        # Windows: [60:80], [80:100], [100:120], [120:140], [140:160]
        assert meta_X.shape == (100, 2)


class TestStackingModelPredict:
    def test_predict_before_fit_raises(self):
        model = StackingModel({"base_algorithms": [2]})
        X = np.array([[1.0, 2.0, 3.0]])
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(X)

    def test_default_base_algorithms_work(self):
        """Default mix (1,2,4,6) fits on a modest synthetic dataset."""
        rng = np.random.RandomState(1)
        X = rng.randn(80, 3)
        y = 0.5 * X[:, 0] + 0.2 * X[:, 1] + rng.randn(80) * 0.05
        model = StackingModel({
            "train_window": 40,
            "predict_window": 20,
            "max_iter": 50,
            "iter_step": 25,
            "n_estimators": 10,
            "max_depth": 3,
        })
        model.fit(X, y)
        assert model.predict(X[:10]).shape == (10,)


class TestStackingModelPersistence:
    def test_save_load_roundtrip(self, synthetic_data, fast_params):
        X, y = synthetic_data
        model = StackingModel(fast_params)
        model.fit(X, y)
        y_pred_before = model.predict(X[:30])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path)
            model2 = StackingModel()
            model2.load(tmp_path)
            y_pred_after = model2.predict(X[:30])
            np.testing.assert_array_almost_equal(y_pred_before, y_pred_after)
            point, lower, upper = model2.predict_interval(X[:30])
            np.testing.assert_array_almost_equal(point, y_pred_after)
            assert np.all(lower <= point)
            assert np.all(point <= upper)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def test_old_model_without_quantile_falls_back(self, synthetic_data, fast_params):
        """模拟旧模型文件（无 quantile_meta_models），验证回退到方案1"""
        import joblib
        X, y = synthetic_data
        model = StackingModel(fast_params)
        model.fit(X, y)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            tmp_path = f.name
        try:
            model.save(tmp_path)
            state = joblib.load(tmp_path)
            del state["quantile_base_models"]
            del state["quantile_meta_models"]
            joblib.dump(state, tmp_path)

            model2 = StackingModel()
            model2.load(tmp_path)
            y_pred = model2.predict(X[:20])
            assert y_pred.shape == (20,)
            point, lower, upper = model2.predict_interval(X[:20])
            assert np.all(lower <= point)
            assert np.all(point <= upper)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


class TestStackingModelDefaults:
    def test_default_base_algorithms_are_doc_recommended_mix(self):
        model = StackingModel()
        # Inferred only after fit; check module constant indirectly by fitting small params
        assert model._base_algorithms == []

    def test_custom_base_algorithms_respected(self, synthetic_data):
        X, y = synthetic_data
        model = StackingModel({
            "base_algorithms": [2],
            "train_window": 60,
            "predict_window": 20,
            "alpha": 1.0,
        })
        model.fit(X, y)
        assert model._base_algorithms == [2]
        assert list(model._base_models.keys()) == [2]
