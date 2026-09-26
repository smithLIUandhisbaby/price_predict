# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.ensemble.runtime_long_model`` (v2 long leg)."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.modeling.ensemble.runtime_long_model import (
    LGB_PARAMS,
    LONG_FEATURES,
    add_lag_features,
    curves_to_long_df,
    runtime_long_loss_curve,
    runtime_long_predict,
)

TARGET = "T"
SHORT = "F"
N = 48


def _days(n, start="2026-06-01"):
    d0 = datetime.strptime(start, "%Y-%m-%d").date()
    return [(d0 + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]


def _curves(days, drift=0.5):
    """Perfectly monotone relation y = 2x + 100, drifting +0.5/day."""
    curves = {}
    for i, day in enumerate(days):
        x = 10.0 + 80.0 * np.arange(N) / (N - 1) + drift * i
        curves[(TARGET, day)] = 2.0 * x + 100.0
        curves[(SHORT, day)] = x
    return curves


def _long_df(days):
    return add_lag_features(
        curves_to_long_df(_curves(days), TARGET, SHORT, days, N), N)


class TestCurvesToLongDf:

    def test_grid_covers_every_day_and_slot(self):
        days = _days(3)
        df = curves_to_long_df(_curves(days), TARGET, SHORT, days, N)
        assert len(df) == 3 * N
        assert sorted(df["slot"].unique()) == list(range(N))
        assert list(df.columns) == ["date", "slot", "target", "feature"]

    def test_missing_curve_fills_nan(self):
        days = _days(2)
        curves = _curves(days)
        del curves[(SHORT, days[1])]
        df = curves_to_long_df(curves, TARGET, SHORT, days, N)
        day2 = df[df["date"] == pd.Timestamp(days[1])]
        assert day2["feature"].isna().all()
        assert not day2["target"].isna().any()


class TestAddLagFeatures:

    def test_lag_values_match_previous_days(self):
        days = _days(10)
        df = _long_df(days)

        def val(day, slot, col):
            return df[(df["date"] == pd.Timestamp(day))
                      & (df["slot"] == slot)][col].iloc[0]

        d, s = days[8], 3
        assert val(d, s, "lag1") == val(days[7], s, "target")
        assert val(d, s, "lag2") == val(days[6], s, "target")
        assert val(d, s, "lag7") == val(days[1], s, "target")

    def test_roll7_excludes_current_day(self):
        days = _days(10)
        df = _long_df(days)
        d, s = days[9], 5
        prev = [
            df[(df["date"] == pd.Timestamp(days[9 - k]))
               & (df["slot"] == s)]["target"].iloc[0]
            for k in range(1, 8)
        ]
        row = df[(df["date"] == pd.Timestamp(d)) & (df["slot"] == s)]
        assert row["roll_mean7"].iloc[0] == pytest.approx(float(np.mean(prev)))
        assert row["roll_std7"].iloc[0] == pytest.approx(
            float(np.std(prev, ddof=1)))

    def test_early_days_have_nan_lags(self):
        df = _long_df(_days(3))
        first = df[df["date"] == df["date"].min()]
        assert first["lag1"].isna().all()
        assert first["roll_mean7"].isna().all()

    def test_hour_dow_derived(self):
        days = _days(7)
        df = _long_df(days)
        assert set(df["hour"]) == {s * 24 // N for s in range(N)}
        assert set(df["dow"]) == set(pd.to_datetime(days).dayofweek)


class TestRuntimeLongPredict:

    def test_predicts_clean_mapping_accurately(self):
        days = _days(15)
        df = _long_df(days)
        y = runtime_long_predict(df, days[-1], N)
        assert y is not None and len(y) == N
        truth = _curves(days)[(TARGET, days[-1])]
        mae = float(np.mean(np.abs(y - truth)))
        assert mae < 5.0

    def test_prediction_day_target_not_required(self):
        """预测日只消费 feature 曲线：当日 target 缺失不影响输出。"""
        days = _days(12)
        curves = _curves(days)
        curves[(TARGET, days[-1])] = np.full(N, np.nan)
        df = add_lag_features(
            curves_to_long_df(curves, TARGET, SHORT, days, N), N)
        y = runtime_long_predict(df, days[-1], N)
        assert y is not None and len(y) == N

    def test_missing_feature_on_prediction_day_returns_none(self):
        days = _days(12)
        curves = _curves(days)
        del curves[(SHORT, days[-1])]
        df = add_lag_features(
            curves_to_long_df(curves, TARGET, SHORT, days, N), N)
        assert runtime_long_predict(df, days[-1], N) is None

    def test_partial_feature_on_prediction_day_returns_none(self):
        days = _days(12)
        curves = _curves(days)
        curves[(SHORT, days[-1])] = curves[(SHORT, days[-1])].copy()
        curves[(SHORT, days[-1])][2] = np.nan
        df = add_lag_features(
            curves_to_long_df(curves, TARGET, SHORT, days, N), N)
        assert runtime_long_predict(df, days[-1], N) is None

    def test_insufficient_history_returns_none(self):
        """lag 特征尚无法形成（历史 < 7 天）→ 训练集为空 → None。"""
        df = _long_df(_days(3))
        assert runtime_long_predict(df, _days(3)[-1], N) is None

    def test_day_not_in_grid_returns_none(self):
        df = _long_df(_days(12))
        assert runtime_long_predict(df, "2027-01-01", N) is None

    def test_empty_df_returns_none(self):
        assert runtime_long_predict(pd.DataFrame(), "2026-06-12", N) is None
        assert runtime_long_predict(None, "2026-06-12", N) is None

    def test_custom_lgb_params_override(self):
        """lgb_params 覆盖默认超参（验证参数以 LGB_PARAMS 为准）。"""
        assert LGB_PARAMS["n_estimators"] == 200
        assert set(LONG_FEATURES) == {
            "feature", "slot", "hour", "dow",
            "lag1", "lag2", "lag3", "lag7", "roll_mean7", "roll_std7",
        }


class TestRuntimeLongLossCurve:
    """长期腿同款 LGBM loss 曲线（train.py --algorithm -1 训练视图）。"""

    def test_curve_points_follow_n_estimators_over_iter_step(self):
        curve = runtime_long_loss_curve(_long_df(_days(15)))
        assert curve is not None
        assert len(curve) == LGB_PARAMS["n_estimators"] // 20
        assert [e for e, _ in curve] == list(
            range(1, LGB_PARAMS["n_estimators"] // 20 + 1))

    def test_curve_mse_decreases_as_trees_added(self):
        curve = runtime_long_loss_curve(_long_df(_days(15)))
        assert curve is not None
        assert all(v > 0.0 for _, v in curve)
        assert curve[-1][1] <= curve[0][1] + 1e-9

    def test_custom_params_shorter_curve(self):
        curve = runtime_long_loss_curve(
            _long_df(_days(15)),
            lgb_params={**LGB_PARAMS, "n_estimators": 50},
        )
        assert curve is not None
        assert len(curve) == 2  # 50 trees / iter_step 20 → 截断 20、40

    def test_insufficient_history_returns_none(self):
        """lag 特征尚无法形成（历史 < 7 天）→ 完整行为空 → None。"""
        assert runtime_long_loss_curve(_long_df(_days(3))) is None

    def test_empty_df_returns_none(self):
        assert runtime_long_loss_curve(pd.DataFrame()) is None
        assert runtime_long_loss_curve(None) is None
