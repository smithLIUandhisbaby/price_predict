# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.ensemble.backtest.simulate_fusion_backtest``."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from src.modeling.ensemble.backtest import (
    DayPrediction,
    simulate_fusion_backtest,
)


def _days(n: int, start: str = "2026-06-01") -> list:
    d0 = datetime.strptime(start, "%Y-%m-%d").date()
    return [(d0 + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]


def _simulator(bias_short=0.0, bias_long=0.0, n_points=8, skip=None):
    """Constant-bias legs: y_short = y_true + bias_short, etc.

    ``skip`` is a set of days the simulator cannot assemble (returns None).
    """
    skip = skip or set()

    def simulate(day):
        if day in skip:
            return None
        y_true = np.full(n_points, 100.0)
        return DayPrediction(
            date=day,
            y_true=y_true,
            y_short=y_true + bias_short,
            y_long=y_true + bias_long,
        )
    return simulate


class TestOnlineWeights:

    def test_first_day_uses_equal_weights(self):
        days = _days(1)
        bt = simulate_fusion_backtest(days, _simulator(), k=3)
        rec = bt.records[0]
        assert rec.w_short_used == pytest.approx(0.5)

    def test_final_weights_favor_lower_error(self):
        days = _days(6)
        bt = simulate_fusion_backtest(days, _simulator(bias_short=1.0, bias_long=4.0), k=3)
        # e_short=1, e_long=4 -> w_short = (1/1.01) / (1/1.01 + 1/4.01)
        expected = (1 / 1.01) / (1 / 1.01 + 1 / 4.01)
        assert bt.weights[0] == pytest.approx(expected, abs=1e-6)
        assert not bt.degraded_equal_weights

    def test_e_short_e_long_populated_when_not_degraded(self):
        days = _days(6)
        bt = simulate_fusion_backtest(days, _simulator(bias_short=1.0, bias_long=4.0), k=3)
        assert bt.e_short == pytest.approx(1.0)
        assert bt.e_long == pytest.approx(4.0)

    def test_missing_long_leg_degrades_to_equal(self):
        """最近窗口无任何 y_long（长期支全缺失）→ e_long 不可得 → 等权。"""
        days = _days(6)

        def simulate(day):
            y_true = np.full(8, 100.0)
            return DayPrediction(
                date=day, y_true=y_true,
                y_short=y_true + 1.0, y_long=None,
            )

        bt = simulate_fusion_backtest(days, simulate, k=3)
        assert bt.degraded_equal_weights
        assert bt.weights == (0.5, 0.5)
        assert bt.e_long is None
        assert bt.e_short is None

    def test_missing_short_leg_degrades_to_equal(self):
        """最近窗口无任何 y_short → e_short 不可得 → 等权。"""
        days = _days(6)

        def simulate(day):
            y_true = np.full(8, 100.0)
            return DayPrediction(
                date=day, y_true=y_true,
                y_short=None, y_long=y_true + 4.0,
            )

        bt = simulate_fusion_backtest(days, simulate, k=3)
        assert bt.degraded_equal_weights
        assert bt.e_long is None
        assert bt.e_short is None


class TestResiduals:

    def test_residuals_from_last_k_days(self):
        days = _days(6)
        bt = simulate_fusion_backtest(days, _simulator(bias_short=1.0), k=3)
        assert bt.n_residual_days == 3
        assert len(bt.residuals) == 3 * 8

    def test_residual_values_match_online_fusion(self):
        """残差 = y_true − 当日在线权重融合输出（逐点）。"""
        days = _days(4)
        bt = simulate_fusion_backtest(days, _simulator(bias_short=1.0, bias_long=4.0), k=2)
        last = bt.records[-1]
        expected = last.y_true - last.fused
        assert np.allclose(bt.residuals[-8:], expected)

    def test_no_records_zero_residuals_and_equal_weights(self):
        days = _days(3)
        bt = simulate_fusion_backtest(days, _simulator(skip=set(days)), k=3)
        assert bt.n_residual_days == 0
        assert len(bt.residuals) == 0
        assert bt.degraded_equal_weights
        assert bt.weights == (0.5, 0.5)


class TestSkippedDays:

    def test_missing_day_not_in_records(self):
        days = _days(5)
        skip = {days[2]}
        bt = simulate_fusion_backtest(days, _simulator(skip=skip), k=5)
        assert [r.date for r in bt.records] == [d for d in days if d != days[2]]

    def test_missing_day_does_not_break_final_weights(self):
        days = _days(6)
        skip = {days[1]}
        bt = simulate_fusion_backtest(
            days, _simulator(bias_short=1.0, bias_long=4.0, skip=skip), k=5,
        )
        assert not bt.degraded_equal_weights
        assert bt.e_short == pytest.approx(1.0)
        assert bt.e_long == pytest.approx(4.0)

    def test_nan_y_true_skipped(self):
        days = _days(3)

        def simulate(day):
            y_true = np.full(8, 100.0)
            if day == days[1]:
                y_true[0] = np.nan
            return DayPrediction(
                date=day, y_true=y_true,
                y_short=y_true, y_long=y_true,
            )

        bt = simulate_fusion_backtest(days, simulate, k=3)
        assert [r.date for r in bt.records] == [days[0], days[2]]


class TestSingleLegDegradation:

    def test_long_only_day_fused_to_long(self):
        """y_long 单支可得时，当日融合退化为纯长期（在线残差诚实反映）。"""
        days = _days(3)

        def simulate_first_day_no_long(day):
            y_true = np.full(8, 100.0)
            has_long = day != days[0]
            return DayPrediction(
                date=day, y_true=y_true,
                y_short=y_true + 1.0,
                y_long=(y_true + 4.0) if has_long else None,
            )

        bt = simulate_fusion_backtest(days, simulate_first_day_no_long, k=3)
        assert np.allclose(bt.records[0].fused, 101.0)

    def test_both_legs_missing_raises(self):
        days = _days(1)

        def simulate(day):
            return DayPrediction(date=day, y_true=np.full(4, 1.0))

        with pytest.raises(ValueError, match="两模型输出均缺失"):
            simulate_fusion_backtest(days, simulate, k=1)
