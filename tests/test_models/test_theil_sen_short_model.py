# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.models.theil_sen_short_model`` (algorithm 8)."""

import numpy as np
import pytest

from src.modeling.models import create_model
from src.modeling.models.theil_sen_short_model import TheilSenBagShortTermModel


class TestFitPredict:

    def test_exact_linear_mapping(self):
        """无噪声线性数据被精确还原（斜率 2、截距 100）。"""
        x = np.linspace(0.0, 100.0, 48)
        y = 2.0 * x + 100.0
        model = TheilSenBagShortTermModel({"bag_rounds": 0})
        model.fit(x, y)
        assert model.beta == pytest.approx(2.0)
        assert model.alpha == pytest.approx(100.0)
        assert np.allclose(model.predict(x), y)

    def test_extrapolates_beyond_training_range(self):
        """范围外沿全局直线延伸，不是常数（与 isotonic clip 的核心差异）。"""
        x = np.linspace(0.0, 100.0, 48)
        y = 2.0 * x + 100.0
        model = TheilSenBagShortTermModel()
        model.fit(x, y)
        out = model.predict(np.array([-50.0, 150.0]))
        assert out[0] == pytest.approx(0.0)
        assert out[1] == pytest.approx(400.0)

    def test_predict_before_fit_raises(self):
        model = TheilSenBagShortTermModel()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(np.array([1.0, 2.0]))

    def test_nan_pairs_masked(self):
        x = np.linspace(0.0, 47.0, 48)
        y = 2.0 * x + 100.0
        x = x.copy()
        y = y.copy()
        x[0] = np.nan
        y[1] = np.nan
        model = TheilSenBagShortTermModel()
        model.fit(x, y)
        assert model.n_pairs == 46
        assert model.beta == pytest.approx(2.0)
        assert model.alpha == pytest.approx(100.0)

    def test_all_nan_pairs_raise(self):
        model = TheilSenBagShortTermModel()
        with pytest.raises(ValueError, match="至少 2 个唯一 X"):
            model.fit(np.full(10, np.nan), np.full(10, np.nan))

    def test_single_unique_x_raises(self):
        model = TheilSenBagShortTermModel()
        with pytest.raises(ValueError, match="至少 2 个唯一 X"):
            model.fit(np.full(10, 50.0), np.linspace(0.0, 9.0, 10))

    def test_length_mismatch_raises(self):
        model = TheilSenBagShortTermModel()
        with pytest.raises(ValueError, match="长度不一致"):
            model.fit(np.array([1.0, 2.0]), np.array([1.0]))

    def test_2d_single_column_accepted(self):
        x = np.linspace(0.0, 10.0, 20).reshape(-1, 1)
        y = 3.0 * x.ravel() + 5.0
        model = TheilSenBagShortTermModel({"bag_rounds": 0})
        model.fit(x, y)
        assert np.allclose(model.predict(x), y)

    def test_2d_multi_column_raises(self):
        model = TheilSenBagShortTermModel()
        with pytest.raises(ValueError, match="单特征曲线"):
            model.fit(np.zeros((10, 3)), np.zeros(10))

    def test_single_outlier_does_not_bend_slope(self):
        """单个极端离群点：斜率仍由点对斜率中位数决定，保持稳健。"""
        x = np.linspace(0.0, 100.0, 50)
        y = 2.0 * x + 100.0
        y[0] += 5000.0
        model = TheilSenBagShortTermModel({"bag_rounds": 0})
        model.fit(x, y)
        assert model.beta == pytest.approx(2.0, abs=0.1)


class TestBagging:

    def test_zero_rounds_equals_full_sample_theil(self):
        x = np.linspace(0.0, 100.0, 40)
        rng = np.random.RandomState(7)
        y = 2.0 * x + 100.0 + rng.normal(0.0, 5.0, x.size)
        model = TheilSenBagShortTermModel({"bag_rounds": 0})
        model.fit(x, y)
        alpha_ref, beta_ref = model._theil_exact(x, y)
        assert model.alpha == pytest.approx(alpha_ref)
        assert model.beta == pytest.approx(beta_ref)
        assert model.bag_used == 0

    def test_same_seed_is_deterministic(self):
        x = np.linspace(0.0, 100.0, 60)
        rng = np.random.RandomState(11)
        y = 2.0 * x + 100.0 + rng.normal(0.0, 8.0, x.size)
        probe = np.linspace(-20.0, 120.0, 15)
        a = TheilSenBagShortTermModel({"bag_rounds": 30, "bag_seed": 42})
        b = TheilSenBagShortTermModel({"bag_rounds": 30, "bag_seed": 42})
        a.fit(x, y)
        b.fit(x, y)
        assert a.alpha == b.alpha
        assert a.beta == b.beta
        assert np.array_equal(a.predict(probe), b.predict(probe))

    def test_bag_counts_on_clean_pool(self):
        x = np.linspace(0.0, 100.0, 144)
        y = 2.0 * x + 100.0
        model = TheilSenBagShortTermModel({"bag_rounds": 30})
        model.fit(x, y)
        assert model.bag_used == 30
        assert model.bag_skipped == 0
        assert model.n_pairs == 144

    def test_falls_back_when_success_ratio_not_met(self):
        """所有重采样都退化（唯一 X < 2）→ 回退全样本精确 Theil-Sen。"""
        # 两个点、每轮只抽到同一个点；搜索一个满足该条件的种子
        seed = next(
            s for s in range(1000)
            if len(set(np.random.RandomState(s).randint(0, 2, 2))) == 1
        )
        x = np.array([0.0, 10.0])
        y = np.array([100.0, 120.0])
        model = TheilSenBagShortTermModel({
            "bag_rounds": 1, "bag_seed": seed, "min_success_ratio": 1.0,
        })
        model.fit(x, y)
        assert model.bag_used == 0
        assert model.bag_skipped == 1
        assert model.beta == pytest.approx(2.0)

    def test_mapper_info_matches_attributes(self):
        x = np.linspace(0.0, 100.0, 144)
        y = 2.0 * x + 100.0
        model = TheilSenBagShortTermModel({"bag_rounds": 5})
        model.fit(x, y)
        info = model.get_mapper_info()
        assert info["n_pairs"] == 144
        assert info["bag_used"] == 5
        assert info["beta"] == pytest.approx(2.0)


class TestLossHistory:

    def test_loss_history_records_training_mae(self):
        x = np.linspace(0.0, 10.0, 20)
        y = 2.0 * x + 100.0
        model = TheilSenBagShortTermModel({"bag_rounds": 0})
        model.fit(x, y)
        history = model.get_loss_history()
        assert len(history) == 1
        _, mae = history[0]
        assert mae == pytest.approx(0.0, abs=1e-9)


class TestRegistry:

    def test_create_model_8_returns_theil_bag(self):
        model = create_model(8, {"bag_rounds": 0})
        assert isinstance(model, TheilSenBagShortTermModel)
