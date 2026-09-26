# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.ensemble.runtime_short_model``.

常规短期腿（``fit_short_model`` / ``is_curve_usable`` / ``fit_short_for_day``）
与应急纯逻辑（``fit_short_pooled_window`` / ``is_curve_complete`` /
``emergency_replay_residuals``，docs/应急版本.md）。
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

from src.modeling.ensemble.runtime_short_model import (
    EMERGENCY_FIT_DAYS,
    emergency_replay_residuals,
    fit_short_for_day,
    fit_short_model,
    fit_short_pooled_window,
    is_curve_complete,
    is_curve_usable,
)

TARGET = "T"
SHORT = "F1"
N = 48
_DATE_FMT = "%Y-%m-%d"


def _days(n, start="2026-06-01"):
    d0 = datetime.strptime(start, _DATE_FMT).date()
    return [(d0 + timedelta(days=i)).strftime(_DATE_FMT) for i in range(n)]


def _pair(day, i=0):
    """Perfectly monotone relation y = 2x + 100, drifting +0.5/day."""
    x = 10.0 + 80.0 * np.arange(N) / (N - 1) + 0.5 * i
    return x, 2.0 * x + 100.0


def _curves(days, stuck=(), missing=(), nan_slots=()):
    """Synthetic curve index keyed by (code, day)."""
    curves = {}
    for i, day in enumerate(days):
        x, y = _pair(day, i)
        if day in stuck:
            x = np.full(N, 50.0)
        if (SHORT, day) in missing or (TARGET, day) in missing:
            continue
        if day in nan_slots:
            x = x.copy()
            x[:3] = np.nan
        curves[(SHORT, day)] = x
        curves[(TARGET, day)] = y
    return curves


def _settings(**over):
    s = {
        "short_train_fallback_days": 2,
        "min_train_points": 48,
        "stuck_unique_ratio": 0.5,
        "isotonic_increasing": True,
    }
    s.update(over)
    return s


# ---------------------------------------------------------------------------
# Regular short-leg gates (regression)
# ---------------------------------------------------------------------------

class TestFitShortModel:

    def test_clean_pair_fits(self):
        x, y = _pair("2026-06-01")
        model, note = fit_short_model(x, y, _settings())
        assert model is not None
        assert "n=" in note

    def test_too_few_points_rejected(self):
        x, y = _pair("2026-06-01")
        model, note = fit_short_model(x[:10], y[:10], _settings())
        assert model is None
        assert "min_train_points" in note

    def test_stuck_feature_rejected(self):
        x, y = _pair("2026-06-01")
        model, note = fit_short_model(np.full(N, 50.0), y, _settings())
        assert model is None
        assert "卡值" in note

    def test_nan_pairs_dropped(self):
        x, y = _pair("2026-06-01")
        x = x.copy()
        x[:5] = np.nan
        model, note = fit_short_model(x, y, _settings(min_train_points=40))
        assert model is not None
        assert note == f"n={N - 5}"


class TestIsCurveUsable:

    def test_none_unusable(self):
        assert not is_curve_usable(None, _settings())

    def test_nan_unusable(self):
        x, _ = _pair("2026-06-01")
        x = x.copy()
        x[0] = np.nan
        assert not is_curve_usable(x, _settings())

    def test_stuck_unusable(self):
        assert not is_curve_usable(np.full(N, 50.0), _settings())

    def test_clean_usable(self):
        x, _ = _pair("2026-06-01")
        assert is_curve_usable(x, _settings())


class TestFitShortForDay:

    def test_fits_prev_day(self):
        days = _days(3)
        model, train_day, _ = fit_short_for_day(
            _curves(days), TARGET, SHORT, days[-1], _settings())
        assert model is not None
        assert train_day == days[-2]

    def test_stuck_prev_falls_back_to_d_minus_2(self):
        days = _days(3)
        curves = _curves(days, stuck={days[-2]})
        model, train_day, _ = fit_short_for_day(
            curves, TARGET, SHORT, days[-1], _settings())
        assert model is not None
        assert train_day == days[-3]

    def test_all_fallback_days_stuck_fails(self):
        days = _days(3)
        curves = _curves(days, stuck={days[-2], days[-3]})
        model, train_day, note = fit_short_for_day(
            curves, TARGET, SHORT, days[-1], _settings())
        assert model is None
        assert train_day is None
        assert "不可用" in note


# ---------------------------------------------------------------------------
# Emergency pure logic (docs/应急版本.md)
# ---------------------------------------------------------------------------

class TestFitShortPooledWindow:

    def test_pools_previous_three_days(self):
        days = _days(4)
        model, used, n_pairs, note = fit_short_pooled_window(
            _curves(days), TARGET, SHORT, days[-1],
            EMERGENCY_FIT_DAYS, _settings(),
        )
        assert model is not None
        # 回看序（D-1, D-2, D-3），与 fallback 优先级一致
        assert used == [days[-2], days[-3], days[-4]]
        assert n_pairs == 3 * N
        assert note == f"pool=3天 n={3 * N}"

    def test_prediction_day_excluded_from_training(self):
        days = _days(4)
        curves = _curves(days)
        # 污染预测日 target（不应参与训练，也不应失败）
        curves[(TARGET, days[-1])] = np.full(N, -999.0)
        model, used, _, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS, _settings(),
        )
        assert model is not None
        assert days[-1] not in used

    def test_missing_days_pooled_from_remainder(self):
        days = _days(4)
        curves = _curves(days)
        del curves[(SHORT, days[-2])]  # D-1 缺失 → 只池化 D-2/D-3
        model, used, n_pairs, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS, _settings(),
        )
        assert model is not None
        assert used == [days[-3], days[-4]]
        assert n_pairs == 2 * N

    def test_no_quality_gate_on_stuck_day(self):
        """应急规则：只要有值就参与拟合，不检查卡值。"""
        days = _days(4)
        curves = _curves(days, stuck={days[-2]})
        model, used, _, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS, _settings(),
        )
        assert model is not None
        assert days[-2] in used

    def test_nan_pairs_dropped_per_day(self):
        days = _days(4)
        curves = _curves(days, nan_slots={days[-2]})
        model, _, n_pairs, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS, _settings(),
        )
        assert model is not None
        assert n_pairs == 3 * N - 3

    def test_all_days_empty_returns_none(self):
        model, used, n_pairs, note = fit_short_pooled_window(
            {}, TARGET, SHORT, "2026-06-04", EMERGENCY_FIT_DAYS, _settings(),
        )
        assert model is None
        assert used == []
        assert n_pairs == 0
        assert "无有效点对" in note

    def test_pooled_model_predicts_monotone_mapping(self):
        days = _days(4)
        curves = _curves(days)
        model, _, _, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS, _settings(),
        )
        x_pred, y_true = _pair(days[-1], len(days) - 1)
        y_hat = np.asarray(model.predict(x_pred), dtype=np.float64)
        # 三天漂移各 0.5 → clip 误差上界 ~3
        assert np.allclose(y_hat, y_true, atol=3.5)


class TestIsCurveComplete:

    def test_none_incomplete(self):
        assert not is_curve_complete(None)

    def test_empty_incomplete(self):
        assert not is_curve_complete(np.array([], dtype=np.float64))

    def test_nan_incomplete(self):
        x, _ = _pair("2026-06-01")
        x = x.copy()
        x[0] = np.nan
        assert not is_curve_complete(x)

    def test_stuck_curve_complete(self):
        """与 is_curve_usable 的区别：应急版不查卡值。"""
        assert is_curve_complete(np.full(N, 50.0))

    def test_clean_complete(self):
        x, _ = _pair("2026-06-01")
        assert is_curve_complete(x)


class TestEmergencyReplayResiduals:

    def test_clean_data_residuals_near_zero(self):
        days = _days(8)
        residuals = emergency_replay_residuals(
            _curves(days), TARGET, SHORT, days[-4:], _settings(),
        )
        assert len(residuals) == 4 * N
        assert np.max(np.abs(residuals)) < 4.0

    def test_nan_target_day_skipped(self):
        days = _days(8)
        curves = _curves(days)
        y = curves[(TARGET, days[-1])].copy()
        y[0] = np.nan
        curves[(TARGET, days[-1])] = y
        residuals = emergency_replay_residuals(
            curves, TARGET, SHORT, days[-4:], _settings(),
        )
        assert len(residuals) == 3 * N

    def test_missing_target_day_skipped(self):
        days = _days(8)
        curves = _curves(days)
        del curves[(TARGET, days[-1])]
        residuals = emergency_replay_residuals(
            curves, TARGET, SHORT, days[-4:], _settings(),
        )
        assert len(residuals) == 3 * N

    def test_incomplete_feature_day_skipped(self):
        days = _days(8)
        curves = _curves(days, nan_slots={days[-1]})
        residuals = emergency_replay_residuals(
            curves, TARGET, SHORT, days[-4:], _settings(),
        )
        assert len(residuals) == 3 * N

    def test_day_without_training_days_skipped(self):
        """当天前三天全缺 → 拟合零点对 → 跳过该天。"""
        days = _days(1)  # 仅有当天：y_true/x_pred 可用但无可拟合历史
        residuals = emergency_replay_residuals(
            _curves(days), TARGET, SHORT, days, _settings(),
        )
        assert len(residuals) == 0

    def test_all_unusable_returns_empty(self):
        residuals = emergency_replay_residuals(
            {}, TARGET, SHORT, _days(4), _settings(),
        )
        assert isinstance(residuals, np.ndarray)
        assert len(residuals) == 0


# ---------------------------------------------------------------------------
# Short-dataset end offset (type='day' real-time, docs/实时电价预测修改.md)
# ---------------------------------------------------------------------------

class TestShortDatasetEndOffset:
    """biz_price_model type='day' 时短期数据集结束日 D-1 → D-2（长度不变）。"""

    def test_offset_values(self):
        from src.modeling.ensemble.runtime_short_model import (
            short_dataset_end_offset,
        )
        assert short_dataset_end_offset("day") == 2
        assert short_dataset_end_offset("dayPrev") == 1
        assert short_dataset_end_offset("") == 1
        assert short_dataset_end_offset(None) == 1

    def test_fit_short_for_day_skips_d_minus_1(self):
        """"day" 且 D-1/D-2 均优质 → 训练日取 D-2（D-1 退出候选）。"""
        days = _days(5)
        day = days[-1]  # D_p
        model, train_day, _ = fit_short_for_day(
            _curves(days), TARGET, SHORT, day, _settings(), model_type="day",
        )
        assert model is not None
        assert train_day == days[-3]  # D-2

    def test_fallback_chain_shifted_past_d_minus_1(self):
        """"day" 且 D-2 卡值 → 回退到 D-3（而非 D-1）。"""
        days = _days(6)
        day = days[-1]  # D_p，D-1=days[-2], D-2=days[-3], D-3=days[-4]
        curves = _curves(days, stuck={days[-3]})
        model, train_day, _ = fit_short_for_day(
            curves, TARGET, SHORT, day, _settings(), model_type="day",
        )
        assert model is not None
        assert train_day == days[-4]  # 回退越过卡值的 D-2 到 D-3

    def test_pooled_window_excludes_d_minus_1(self):
        """"day" 池化窗口 = [D-2, D-3, D-4]，D-1 不参与。"""
        days = _days(8)
        day = days[-1]
        _, used_days, _, _ = fit_short_pooled_window(
            _curves(days), TARGET, SHORT, day, 3, _settings(),
            model_type="day",
        )
        assert used_days == [days[-3], days[-4], days[-5]]

    def test_pooled_fit_unaffected_by_d_minus_1_pollution(self):
        """"day" 且 D-1 目标值被放大 → 池化拟合输出不变（D-1 已退出）。"""
        days = _days(8)
        day = days[-1]
        clean = _curves(days)
        polluted = dict(clean)
        y_big = np.asarray(polluted[(TARGET, days[-2])], dtype=np.float64)
        polluted[(TARGET, days[-2])] = y_big * 100.0  # D-1 污染

        m_a, *_ = fit_short_pooled_window(
            clean, TARGET, SHORT, day, 3, _settings(), model_type="day")
        m_b, *_ = fit_short_pooled_window(
            polluted, TARGET, SHORT, day, 3, _settings(), model_type="day")
        x_d = clean[(SHORT, day)]
        assert np.allclose(m_a.predict(x_d), m_b.predict(x_d))

    def test_replay_residuals_shifted_window_ignores_d_minus_1(self):
        """"day" 回放：污染回放日 D_p 的 X-1 目标 → 残差不变。"""
        days = _days(9)
        replay = [days[-1]]            # 单一回放日，其 X-1 = days[-2]
        clean = _curves(days)
        distracted = dict(clean)
        y_val = np.asarray(clean[(TARGET, days[-2])], dtype=np.float64)
        distracted[(TARGET, days[-2])] = y_val * 100.0  # 污染 X-1 目标

        r_a = emergency_replay_residuals(
            clean, TARGET, SHORT, replay, _settings(), model_type="day")
        r_b = emergency_replay_residuals(
            distracted, TARGET, SHORT, replay, _settings(), model_type="day")
        assert len(r_a) == N
        assert np.allclose(r_a, r_b)
