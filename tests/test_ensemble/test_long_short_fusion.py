# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.ensemble.long_short_fusion`` (pure math layer)."""

import numpy as np
import pytest

from src.modeling.ensemble.long_short_fusion import (
    SHORT_MAPPER_ISOTONIC,
    SHORT_MAPPER_THEIL_BAG,
    LongShortFusionModel,
    fuse_curves,
    inverse_error_weights,
    residual_interval,
    resolve_short_mapper,
    validate_fusion_settings,
)


class TestInverseErrorWeights:

    def test_none_errors_equal_weights(self):
        """上线首日/回测无有效日 → 等权。"""
        assert inverse_error_weights(None, 100.0) == (0.5, 0.5)
        assert inverse_error_weights(10.0, None) == (0.5, 0.5)

    def test_lower_error_gets_higher_weight(self):
        w_s, w_l = inverse_error_weights(1.0, 4.0)
        assert w_s > w_l
        assert w_s + w_l == pytest.approx(1.0)

    def test_normalization_with_eps(self):
        w_s, w_l = inverse_error_weights(0.0, 0.0, eps=0.01)
        assert w_s == pytest.approx(0.5)
        assert w_l == pytest.approx(0.5)

    def test_floor_bounds_short_weight(self):
        w_s, w_l = inverse_error_weights(100.0, 1.0, floor=0.3)
        assert w_s == pytest.approx(0.3)
        assert w_l == pytest.approx(0.7)

    def test_cap_bounds_short_weight(self):
        w_s, w_l = inverse_error_weights(1.0, 100.0, cap=0.8)
        assert w_s == pytest.approx(0.8)
        assert w_l == pytest.approx(0.2)


class TestFuseCurves:

    def test_convex_combination(self):
        y_s = np.array([10.0, 20.0])
        y_l = np.array([30.0, 40.0])
        fused = fuse_curves(y_s, y_l, 0.25)
        assert np.allclose(fused, [25.0, 35.0])

    def test_extreme_weights(self):
        y_s = np.array([1.0])
        y_l = np.array([9.0])
        assert fuse_curves(y_s, y_l, 1.0)[0] == pytest.approx(1.0)
        assert fuse_curves(y_s, y_l, 0.0)[0] == pytest.approx(9.0)


class TestResidualInterval:

    def test_quantile_interval_brackets_point(self):
        y = np.array([100.0, 200.0])
        residuals = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
        lower, upper = residual_interval(y, residuals, 0.05, 0.95)
        assert np.all(lower <= y)
        assert np.all(upper >= y)
        assert lower[0] < 100.0 < upper[0]

    def test_empty_residuals_zero_width(self):
        y = np.array([100.0, 200.0])
        lower, upper = residual_interval(y, np.array([]))
        assert np.allclose(lower, y)
        assert np.allclose(upper, y)

    def test_nan_residuals_filtered(self):
        y = np.array([100.0])
        residuals = np.array([np.nan, -2.0, 2.0])
        lower, upper = residual_interval(y, residuals, 0.05, 0.95)
        assert lower[0] <= 100.0 <= upper[0]
        assert lower[0] < 100.0 < upper[0]

    def test_asymmetric_residuals(self):
        """残差全为正（系统性低估）时 lower 被夹回点预测、upper 上移。"""
        y = np.array([100.0])
        residuals = np.array([5.0, 10.0, 15.0])
        lower, upper = residual_interval(y, residuals, 0.05, 0.95)
        assert lower[0] == pytest.approx(100.0)
        assert upper[0] == pytest.approx(114.5)  # quantile(0.95) of 5/10/15

    def test_lower_never_exceeds_point(self):
        """保证 lower <= point <= upper 即便分位组合异常。"""
        y = np.array([100.0])
        residuals = np.array([-100.0, 100.0])
        lower, upper = residual_interval(y, residuals, 0.4, 0.6)
        # 0.4/0.6 分位可能在 0 附近，但 lower/upper 仍需夹住点预测
        assert lower[0] <= 100.0 <= upper[0]


class TestValidateFusionSettings:

    def test_missing_section_raises(self):
        with pytest.raises(ValueError, match="配置缺失"):
            validate_fusion_settings({})

    def test_disabled_raises(self):
        with pytest.raises(ValueError, match="未启用"):
            validate_fusion_settings({"enabled": False, "short_feature": "F"})

    def test_empty_short_feature_raises(self):
        with pytest.raises(ValueError, match="short_feature"):
            validate_fusion_settings(
                {"enabled": True, "short_feature": "  "})

    def test_valid_settings_pass_through(self):
        settings = {"enabled": True, "short_feature": "F"}
        assert validate_fusion_settings(settings) is settings

    def test_invalid_mapper_raises(self):
        with pytest.raises(ValueError, match="未知的短期腿 mapper"):
            validate_fusion_settings({
                "enabled": True, "short_feature": "F",
                "short_mapper": "lasso",
            })

    def test_invalid_by_type_mapper_raises(self):
        with pytest.raises(ValueError, match="short_mapper_by_type"):
            validate_fusion_settings({
                "enabled": True, "short_feature": "F",
                "short_mapper_by_type": {"day": "ridge"},
            })

    def test_valid_theil_bag_settings_pass(self):
        settings = {
            "enabled": True, "short_feature": "F",
            "short_mapper": "isotonic",
            "short_mapper_by_type": {"day": "theil_bag"},
        }
        assert validate_fusion_settings(settings) is settings


class TestResolveShortMapper:
    """mapper 解析：by_type 覆盖 > 全局默认 > isotonic。"""

    def test_default_is_isotonic(self):
        assert resolve_short_mapper({}, "day") == SHORT_MAPPER_ISOTONIC
        assert resolve_short_mapper({}, "") == SHORT_MAPPER_ISOTONIC

    def test_by_type_overrides_only_listed_type(self):
        settings = {"short_mapper_by_type": {"day": "theil_bag"}}
        assert resolve_short_mapper(settings, "day") == SHORT_MAPPER_THEIL_BAG
        assert resolve_short_mapper(
            settings, "dayPrev") == SHORT_MAPPER_ISOTONIC
        assert resolve_short_mapper(settings, None) == SHORT_MAPPER_ISOTONIC

    def test_global_default_applies_to_unlisted_types(self):
        settings = {"short_mapper": "theil_bag"}
        assert resolve_short_mapper(
            settings, "dayPrev") == SHORT_MAPPER_THEIL_BAG

    def test_unknown_mapper_raises(self):
        with pytest.raises(ValueError, match="未知的短期腿 mapper"):
            resolve_short_mapper({"short_mapper": "lasso"}, "day")


class TestLongShortFusionModel:

    def test_fit_raises_runtime_error(self):
        """运行时算法：无离线训练。"""
        model = LongShortFusionModel()
        with pytest.raises(RuntimeError, match="运行时算法"):
            model.fit(np.zeros((3, 2)), np.zeros(3))

    def test_predict_raises_runtime_error(self):
        model = LongShortFusionModel()
        with pytest.raises(RuntimeError, match="无独立 predict"):
            model.predict(np.zeros((3, 2)))

    def test_combine_equal_weights_without_errors(self):
        model = LongShortFusionModel()
        y_s = np.array([10.0, 10.0])
        y_l = np.array([20.0, 20.0])
        fused, w_s, w_l = model.combine(y_s, y_l, None, None)
        assert w_s == pytest.approx(0.5)
        assert np.allclose(fused, [15.0, 15.0])

    def test_combine_weights_by_error(self):
        model = LongShortFusionModel({"error_eps": 0.01})
        y_s = np.array([10.0])
        y_l = np.array([20.0])
        _, w_s, w_l = model.combine(y_s, y_l, 1.0, 4.0)
        assert w_s > w_l
        assert w_s + w_l == pytest.approx(1.0)

    def test_combine_respects_floor_cap_params(self):
        model = LongShortFusionModel({
            "short_weight_floor": 0.2, "short_weight_cap": 0.9,
        })
        y_s = np.array([1.0])
        y_l = np.array([2.0])
        _, w_s_floor, _ = model.combine(y_s, y_l, 100.0, 1.0)
        assert w_s_floor == pytest.approx(0.2)
        _, w_s_cap, _ = model.combine(y_s, y_l, 1.0, 100.0)
        assert w_s_cap == pytest.approx(0.9)

    def test_interval_delegates_to_residual_interval(self):
        model = LongShortFusionModel()
        y = np.array([100.0])
        lower, upper = model.interval(y, np.array([-5.0, 5.0]), 0.05, 0.95)
        assert lower[0] <= 100.0 <= upper[0]

    def test_loss_history_empty(self):
        assert LongShortFusionModel().get_loss_history() == []
