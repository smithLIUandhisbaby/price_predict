# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.ensemble.runtime_short_model``.

常规短期腿（``fit_short_model`` / ``is_curve_usable`` / ``fit_short_for_day``）
与应急纯逻辑（``fit_short_pooled_window`` / ``is_curve_complete`` /
``emergency_replay_residuals``，docs/应急版本.md）。
"""

from datetime import datetime, timedelta
import logging
from unittest.mock import patch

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
    is_target_available,
    pooled_window_report,
    resolve_short_end_offset,
    short_dataset_end_offset,
)
from src.modeling.models.isotonic_short_model import IsotonicShortTermModel
from src.modeling.models.theil_sen_short_model import TheilSenBagShortTermModel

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


class TestShortMapperDispatch:
    """short_mapper / short_mapper_by_type 决定池化模型的映射器。"""

    def test_default_settings_use_isotonic(self):
        days = _days(4)
        model, _, _, _ = fit_short_pooled_window(
            _curves(days), TARGET, SHORT, days[-1],
            EMERGENCY_FIT_DAYS, _settings(), model_type="dayPrev",
        )
        assert isinstance(model, IsotonicShortTermModel)

    def test_global_theil_mapper_selected(self):
        days = _days(4)
        model, _, _, _ = fit_short_pooled_window(
            _curves(days), TARGET, SHORT, days[-1],
            EMERGENCY_FIT_DAYS, _settings(short_mapper="theil_bag"),
        )
        assert isinstance(model, TheilSenBagShortTermModel)

    def test_mapper_by_type_overrides_realtime_only(self):
        days = _days(4)
        settings = _settings(short_mapper_by_type={"day": "theil_bag"})
        model_day, _, _, _ = fit_short_pooled_window(
            _curves(days), TARGET, SHORT, days[-1],
            EMERGENCY_FIT_DAYS, settings, model_type="day",
        )
        model_prev, _, _, _ = fit_short_pooled_window(
            _curves(days), TARGET, SHORT, days[-1],
            EMERGENCY_FIT_DAYS, settings, model_type="dayPrev",
        )
        assert isinstance(model_day, TheilSenBagShortTermModel)
        assert isinstance(model_prev, IsotonicShortTermModel)

    def test_theil_pooled_extrapolates_beyond_range(self):
        """线性样本（y=2x+100）越界点沿全局斜率外推，不再是直线常量。"""
        days = _days(4)
        model, _, _, _ = fit_short_pooled_window(
            _curves(days), TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS,
            _settings(short_mapper="theil_bag"),
        )
        x_pred, _ = _pair(days[-1], len(days) - 1)
        x_beyond = x_pred + 100.0
        y_hat = np.asarray(model.predict(x_beyond), dtype=np.float64)
        assert np.allclose(y_hat, 2.0 * x_beyond + 100.0, atol=1e-6)
        assert np.ptp(y_hat) > 10.0

    def test_theil_degenerate_x_returns_none(self):
        """池化窗口唯一 X < 2：theil 提前拦截，由调用方走 LGBM 兜底。"""
        days = _days(4)
        curves = _curves(days, stuck=set(days))
        model, used, n_pairs, note = fit_short_pooled_window(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS,
            _settings(short_mapper="theil_bag"),
        )
        assert model is None
        assert used == [days[-2], days[-3], days[-4]]
        assert n_pairs == 3 * N
        assert "唯一 X" in note

    def test_fit_short_for_day_uses_mapper_by_type(self):
        days = _days(3)
        model_day, _, _ = fit_short_for_day(
            _curves(days), TARGET, SHORT, days[-1],
            _settings(short_mapper_by_type={"day": "theil_bag"}),
            model_type="day",
        )
        model_prev, _, _ = fit_short_for_day(
            _curves(days), TARGET, SHORT, days[-1],
            _settings(short_mapper_by_type={"day": "theil_bag"}),
            model_type="dayPrev",
        )
        assert isinstance(model_day, TheilSenBagShortTermModel)
        assert isinstance(model_prev, IsotonicShortTermModel)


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
# Short-dataset end-offset sliding (type='day' real-time,
# docs/实时电价预测修改.md §10)
# ---------------------------------------------------------------------------

class TestShortDatasetEndOffsetSliding:
    """type='day' 的短期数据集结束日按 D-1 目标可得性在 D-1/D-2 间滑动。"""

    def test_max_offset_values(self):
        """``short_dataset_end_offset`` 是装载上界：'day' → 2，其余 → 1。"""
        assert short_dataset_end_offset("day") == 2
        assert short_dataset_end_offset("dayPrev") == 1
        assert short_dataset_end_offset("") == 1
        assert short_dataset_end_offset(None) == 1

    def test_is_target_available_gates(self):
        _, y = _pair("2026-06-01")
        assert is_target_available(y)
        partial = y.copy()
        partial[:3] = np.nan
        assert is_target_available(partial)          # 部分 NaN 仍可得
        assert not is_target_available(y * np.nan)   # 全 NaN 不可得
        assert not is_target_available(np.array([], dtype=np.float64))
        assert not is_target_available(None)

    def test_is_target_available_illegal_input_no_raise(self):
        """非法输入判不可得，不抛异常。"""
        assert is_target_available(np.array(["a", "b"])) is False
        assert is_target_available("not-a-curve") is False

    def test_resolve_offset_uses_d_minus_1_when_target_present(self):
        days = _days(5)
        assert resolve_short_end_offset(
            _curves(days), TARGET, "day", days[-1]) == 1

    def test_resolve_offset_slides_when_target_missing(self):
        days = _days(5)
        curves = _curves(days)
        del curves[(TARGET, days[-2])]                     # D-1 目标整行缺失
        assert resolve_short_end_offset(
            curves, TARGET, "day", days[-1]) == 2

    def test_resolve_offset_slides_when_target_all_nan(self):
        days = _days(5)
        curves = _curves(days)
        curves[(TARGET, days[-2])] = np.full(N, np.nan)
        assert resolve_short_end_offset(
            curves, TARGET, "day", days[-1]) == 2

    def test_resolve_offset_dayprev_always_d_minus_1(self):
        """日前目标不变：即便 D-1 目标缺失也恒为 D-1。"""
        days = _days(5)
        curves = _curves(days)
        del curves[(TARGET, days[-2])]
        for model_type in ("dayPrev", "", None):
            assert resolve_short_end_offset(
                curves, TARGET, model_type, days[-1]) == 1

    def test_resolve_offset_invalid_input_is_conservative(self):
        """日/曲线索引非法 → 告警并保守取上界，不冒泡异常。"""
        import src.modeling.ensemble.runtime_short_model as rsm

        days = _days(5)
        curves = _curves(days)
        assert resolve_short_end_offset(
            curves, TARGET, "day", "2026/06/15") == 2
        assert resolve_short_end_offset(
            object(), TARGET, "day", days[-1]) == 2
        # 非 'day' 连日期都不解析：_parse_date 抛异常也照常返回 1
        with patch.object(rsm, "_parse_date", side_effect=ValueError("boom")):
            assert resolve_short_end_offset(
                curves, TARGET, "dayPrev", "bad-day") == 1

    def test_hot_path_parses_day_once(self):
        """热路径不重复 strptime：两个日期选择函数各只解析一次。"""
        import src.modeling.ensemble.runtime_short_model as rsm

        days = _days(5)
        curves = _curves(days)
        real = rsm._parse_date
        calls = []
        with patch.object(
            rsm, "_parse_date",
            side_effect=lambda d: (calls.append(d), real(d))[1],
        ):
            fit_short_for_day(
                curves, TARGET, SHORT, days[-1], _settings(), model_type="day")
            assert calls == [days[-1]]
            calls.clear()
            fit_short_pooled_window(
                curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS,
                _settings(), model_type="day")
            assert calls == [days[-1]]

    def test_offset_debug_log_reports_destination(self, caplog):
        """两个分支都记 DEBUG，且明确写出滑到哪一天。"""
        days = _days(5)
        curves = _curves(days)
        slid = _curves(days)
        del slid[(TARGET, days[-2])]
        with caplog.at_level(logging.DEBUG, logger="runtime_short_model"):
            resolve_short_end_offset(curves, TARGET, "day", days[-1])
            resolve_short_end_offset(slid, TARGET, "day", days[-1])
        messages = [rec.getMessage() for rec in caplog.records]
        assert any("可得 → 结束于 D-1" in m for m in messages)
        assert any("不可得 → 滑动至 D-2" in m for m in messages)

    def test_fit_short_for_day_uses_d_minus_1_when_target_present(self):
        """D-1 目标可得 → 训练日取 D-1（不再无条件跳过）。"""
        days = _days(5)
        model, train_day, _ = fit_short_for_day(
            _curves(days), TARGET, SHORT, days[-1], _settings(),
            model_type="day",
        )
        assert model is not None
        assert train_day == days[-2]                     # D-1

    def test_fit_short_for_day_slides_to_d_minus_2_when_target_missing(self):
        """D-1 目标缺失 → 训练日滑到 D-2。"""
        days = _days(5)
        curves = _curves(days)
        del curves[(TARGET, days[-2])]
        model, train_day, _ = fit_short_for_day(
            curves, TARGET, SHORT, days[-1], _settings(), model_type="day",
        )
        assert model is not None
        assert train_day == days[-3]                     # D-2

    def test_fit_short_for_day_falls_back_after_slide(self):
        """滑动后的候选链：D-2 卡值 → 回退 D-3（而非跳回 D-1）。"""
        days = _days(6)
        curves = _curves(days, stuck={days[-3]})         # D-2 特征卡值
        del curves[(TARGET, days[-2])]                   # D-1 目标缺失 → 起始 D-2
        model, train_day, _ = fit_short_for_day(
            curves, TARGET, SHORT, days[-1], _settings(), model_type="day",
        )
        assert model is not None
        assert train_day == days[-4]                     # 回退到 D-3

    def test_pooled_window_slides_with_target_availability(self):
        """池化窗口：可得 → [D-1..D-3]；不可得 → [D-2..D-4]。"""
        days = _days(8)
        day = days[-1]
        _, used_ok, n_ok, _ = fit_short_pooled_window(
            _curves(days), TARGET, SHORT, day, EMERGENCY_FIT_DAYS,
            _settings(), model_type="day",
        )
        assert used_ok == [days[-2], days[-3], days[-4]]
        assert n_ok == 3 * N

        curves = _curves(days)
        del curves[(TARGET, days[-2])]
        _, used_slid, n_slid, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, day, EMERGENCY_FIT_DAYS,
            _settings(), model_type="day",
        )
        assert used_slid == [days[-3], days[-4], days[-5]]
        assert n_slid == 3 * N

    def test_pooled_fit_after_slide_matches_manual_window(self):
        """D-1 目标缺失时不消费 D-1：结果 = 手工池化 [D-2, D-3, D-4]。"""
        days = _days(8)
        day = days[-1]
        curves = _curves(days)
        curves[(TARGET, days[-2])] = np.full(N, np.nan)
        model, used, _, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, day, EMERGENCY_FIT_DAYS, _settings(),
            model_type="day",
        )
        assert used == [days[-3], days[-4], days[-5]]
        ref, _ = fit_short_model(
            np.concatenate([curves[(SHORT, d)] for d in used]),
            np.concatenate([curves[(TARGET, d)] for d in used]),
            _settings(),
        )
        x_day = curves[(SHORT, day)]
        assert np.allclose(model.predict(x_day), ref.predict(x_day))

    def test_pooled_window_report_matches_fit_window(self):
        """诊断窗口与拟合窗口同口径（同用滑动结束日）。"""
        days = _days(8)
        day = days[-1]
        curves = _curves(days)
        del curves[(TARGET, days[-2])]
        report = pooled_window_report(
            curves, TARGET, SHORT, day, EMERGENCY_FIT_DAYS, model_type="day",
        )
        _, used, _, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, day, EMERGENCY_FIT_DAYS, _settings(),
            model_type="day",
        )
        for d in used:
            assert d in report
        assert days[-2] not in report                    # D-1 已滑出窗口

    def test_replay_residuals_slide_per_replay_day(self):
        """回放日逐日解析：只影响自身 X-1 缺失的那一天。"""
        days = _days(12)
        replay = [days[-6], days[-1]]
        base = _curves(days)
        slid = _curves(days)
        # 仅让第一个回放日的 X-1 目标不可得（不影响第二个回放日的窗口）
        slid[(TARGET, days[-7])] = np.full(N, np.nan)

        r_base = emergency_replay_residuals(
            base, TARGET, SHORT, replay, _settings(), model_type="day")
        r_slid = emergency_replay_residuals(
            slid, TARGET, SHORT, replay, _settings(), model_type="day")
        assert len(r_base) == 2 * N
        assert len(r_slid) == 2 * N
        assert np.allclose(r_base[N:], r_slid[N:])       # 第二天不受影响
        assert not np.allclose(r_base[:N], r_slid[:N])   # 第一天窗口滑动

    def test_dayprev_window_unchanged_with_missing_target(self):
        """日前模型不滑动：D-1 仍为候选日，仅因目标缺失被跳过。"""
        days = _days(8)
        curves = _curves(days)
        del curves[(TARGET, days[-2])]
        _, used, _, _ = fit_short_pooled_window(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS,
            _settings(), model_type="dayPrev",
        )
        assert used == [days[-3], days[-4]]
        report = pooled_window_report(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS,
            model_type="dayPrev",
        )
        assert f"{days[-2]} 目标缺失" in report


# ---------------------------------------------------------------------------
# Pooled-window diagnostics (保序降级可见化)
# ---------------------------------------------------------------------------

class TestPooledWindowReport:
    """池化窗口逐日诊断：指出每天缺的是特征侧还是目标侧。"""

    def test_all_days_available_reports_pair_counts(self):
        days = _days(4)
        report = pooled_window_report(
            _curves(days), TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS)
        assert report == ", ".join(
            f"{d} n={N}" for d in (days[-2], days[-3], days[-4])
        )

    def test_missing_target_side_identified(self):
        days = _days(4)
        curves = _curves(days)
        del curves[(TARGET, days[-2])]
        report = pooled_window_report(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS)
        assert f"{days[-2]} 目标缺失" in report
        assert f"{days[-3]} n={N}" in report

    def test_missing_feature_side_identified(self):
        days = _days(4)
        curves = _curves(days)
        del curves[(SHORT, days[-3])]
        report = pooled_window_report(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS)
        assert f"{days[-3]} 特征缺失" in report

    def test_missing_both_sides_identified(self):
        days = _days(4)
        curves = _curves(days)
        del curves[(SHORT, days[-4])]
        del curves[(TARGET, days[-4])]
        report = pooled_window_report(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS)
        assert f"{days[-4]} 特征与目标均缺失" in report

    def test_all_nan_day_identified(self):
        days = _days(4)
        curves = _curves(days)
        curves[(SHORT, days[-2])] = np.full(N, np.nan)
        report = pooled_window_report(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS)
        assert f"{days[-2]} 无有效点对(全NaN)" in report

    def test_empty_window_lists_every_day(self):
        """保序失效场景（生产实时模型）：三天全缺 → 逐日列出缺失侧。"""
        days = _days(4)
        report = pooled_window_report(
            {}, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS)
        for d in (days[-2], days[-3], days[-4]):
            assert f"{d} 特征与目标均缺失" in report

    def test_real_time_window_slides_with_target_availability(self):
        """"day" 诊断窗口随可得性滑动（可得 D-1 起 / 不可得 D-2 起）。"""
        days = _days(8)
        report_ok = pooled_window_report(
            _curves(days), TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS,
            model_type="day")
        for d in (days[-2], days[-3], days[-4]):
            assert d in report_ok
        assert days[-5] not in report_ok

        curves = _curves(days)
        del curves[(TARGET, days[-2])]
        report_slid = pooled_window_report(
            curves, TARGET, SHORT, days[-1], EMERGENCY_FIT_DAYS,
            model_type="day")
        for d in (days[-3], days[-4], days[-5]):
            assert d in report_slid
        assert days[-2] not in report_slid
