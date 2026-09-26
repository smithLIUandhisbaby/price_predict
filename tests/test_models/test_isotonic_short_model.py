# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.models.isotonic_short_model.IsotonicShortTermModel``."""

import numpy as np
import pytest

from src.modeling.models import create_model
from src.modeling.models.isotonic_short_model import IsotonicShortTermModel


class TestFitPredict:

    def test_exact_linear_mapping(self):
        """y = 2x + 100 is monotone — isotonic reproduces it exactly."""
        x = np.linspace(10.0, 90.0, 48)
        y = 2.0 * x + 100.0
        model = IsotonicShortTermModel()
        model.fit(x, y)
        assert np.allclose(model.predict(x), y)

    def test_predict_before_fit_raises(self):
        model = IsotonicShortTermModel()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(np.array([1.0, 2.0]))

    def test_clip_out_of_bounds(self):
        """out_of_bounds="clip": predictions beyond the training range are
        clipped to the boundary prices (突破行情由长期模型补偿)."""
        x = np.linspace(0.0, 100.0, 50)
        y = 2.0 * x
        model = IsotonicShortTermModel()
        model.fit(x, y)
        out = model.predict(np.array([-50.0, 150.0]))
        assert out[0] == pytest.approx(0.0)
        assert out[1] == pytest.approx(200.0)

    def test_nan_pairs_masked(self):
        """NaN in either curve removes the pair; remaining pairs still fit."""
        x = np.linspace(0.0, 47.0, 48)
        y = x.copy()
        x[0] = np.nan
        y[1] = np.nan
        model = IsotonicShortTermModel()
        model.fit(x, y)
        assert np.isfinite(model.predict(np.array([10.0]))).all()

    def test_all_nan_pairs_raise(self):
        model = IsotonicShortTermModel()
        with pytest.raises(ValueError, match="训练点对为空"):
            model.fit(np.full(10, np.nan), np.full(10, np.nan))

    def test_length_mismatch_raises(self):
        model = IsotonicShortTermModel()
        with pytest.raises(ValueError, match="长度不一致"):
            model.fit(np.array([1.0, 2.0]), np.array([1.0]))

    def test_2d_single_column_accepted(self):
        """(n, 1) matrices are accepted for BaseModel interface parity."""
        x = np.linspace(0.0, 10.0, 20).reshape(-1, 1)
        y = np.linspace(0.0, 10.0, 20)
        model = IsotonicShortTermModel()
        model.fit(x, y)
        out = model.predict(x)
        assert np.allclose(out, y)

    def test_2d_multi_column_raises(self):
        model = IsotonicShortTermModel()
        x = np.zeros((10, 3))
        with pytest.raises(ValueError, match="单特征曲线"):
            model.fit(x, np.zeros(10))

    def test_decreasing_direction(self):
        """increasing=False fits a decreasing mapping."""
        x = np.linspace(0.0, 10.0, 20)
        y = -x
        model = IsotonicShortTermModel({"increasing": False})
        model.fit(x, y)
        assert model.predict(np.array([5.0]))[0] == pytest.approx(-5.0)


class TestLossHistory:

    def test_loss_history_records_training_mae(self):
        x = np.linspace(0.0, 10.0, 20)
        y = 2.0 * x
        model = IsotonicShortTermModel()
        model.fit(x, y)
        history = model.get_loss_history()
        assert len(history) == 1
        _, mae = history[0]
        assert mae == pytest.approx(0.0, abs=1e-9)


class TestRegistry:

    def test_create_model_7_returns_isotonic(self):
        model = create_model(7, {"increasing": True})
        assert isinstance(model, IsotonicShortTermModel)
