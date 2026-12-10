# -*- coding: utf-8 -*-
"""Tests for the algorithm-4 out-of-sample residual estimator."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.db.data_rules import get_relevant_data_columns
from src.modeling.long_term import interval_estimator as ie_mod


def _frames(dates, actual_values, feature_codes=("A", "B"), data_point=24):
    """Build fake boundary/actual frames for the replay dates."""
    cols = get_relevant_data_columns(data_point)
    boundary_rows = []
    actual_rows = []
    for i, day in enumerate(dates):
        for code in feature_codes:
            row = {"index_code": code, "data_date": day}
            row.update({c: 100.0 for c in cols})
            boundary_rows.append(row)
        row = {"index_code": "target", "data_date": day}
        row.update({c: actual_values[i] for c in cols})
        actual_rows.append(row)
    return pd.DataFrame(boundary_rows), pd.DataFrame(actual_rows)


class TestResolveReplayDates:
    def test_excludes_training_window_and_is_sorted(self):
        captured = {}

        def fake_query(conn, sql):
            captured["sql"] = sql
            return pd.DataFrame({"data_date": ["2026-10-28", "2026-10-27"]})

        slots = [{"startDate": "2026-06-01", "endDate": "2026-09-30"}]
        with patch.object(ie_mod, "query_to_dataframe", side_effect=fake_query):
            dates = ie_mod.resolve_replay_dates(
                MagicMock(), "target", slots, "2026-11-30", 30,
            )
        assert dates == ["2026-10-27", "2026-10-28"]
        assert "data_date >= '2026-10-01'" in captured["sql"]
        assert "data_date <= '2026-11-29'" in captured["sql"]
        assert "LIMIT 30" in captured["sql"]

    def test_no_out_of_sample_dates_fails_closed(self):
        slots = [{"startDate": "2026-06-01", "endDate": "2026-12-01"}]
        with patch.object(ie_mod, "query_to_dataframe") as query:
            dates = ie_mod.resolve_replay_dates(
                MagicMock(), "target", slots, "2026-11-30", 30,
            )
        assert dates == []
        query.assert_not_called()

    def test_allow_in_sample_fallback_uses_training_tail(self):
        captured = {}

        def fake_query(conn, sql):
            captured["sql"] = sql
            return pd.DataFrame({"data_date": ["2026-09-29"]})

        slots = [{"startDate": "2026-06-01", "endDate": "2026-09-30"}]
        with patch.object(ie_mod, "query_to_dataframe", side_effect=fake_query):
            dates = ie_mod.resolve_replay_dates(
                MagicMock(), "target", slots, "2026-10-01", 30,
                allow_in_sample_fallback=True,
            )
        assert dates == ["2026-09-29"]
        assert "2026-09-30" not in captured["sql"] or "data_date <= '2026-09-30'" in captured["sql"]


class TestEstimateResiduals:
    def test_residuals_are_true_minus_pred_and_never_fit(self):
        dates = ["2026-10-01", "2026-10-02"]
        boundaries, actuals = _frames(dates, [100.0, 200.0])
        settings = {"replay_days": 30, "min_replay_days": 1}

        model = MagicMock(spec=["predict"])
        model.predict.side_effect = [
            np.full(24, 90.0),   # residual +10
            np.full(24, 180.0),  # residual +20
        ]

        with patch.object(ie_mod, "resolve_replay_dates", return_value=dates), \
             patch.object(ie_mod, "load_replay_frames", return_value=(boundaries, actuals)), \
             patch.object(ie_mod, "build_X_from_raw", return_value=pd.DataFrame(np.zeros((24, 2)))), \
             patch.object(ie_mod, "validate_predict_data"):
            residuals = ie_mod.estimate_residuals(
                MagicMock(), model, 42, "target", ["A", "B"],
                [], 24, "2026-11-30", settings,
            )
        assert len(residuals) == 48
        assert np.all(residuals[:24] == 10.0)
        assert np.all(residuals[24:] == 20.0)
        assert model.predict.call_count == 2
        assert not hasattr(model, "fit")

    def test_nan_values_are_filtered(self):
        dates = ["2026-10-01"]
        boundaries, actuals = _frames(dates, [100.0])
        actuals.loc[actuals.index[0], "data0100"] = np.nan
        settings = {"replay_days": 30, "min_replay_days": 1}

        model = MagicMock(spec=["predict"])
        model.predict.return_value = np.full(24, 90.0)

        with patch.object(ie_mod, "resolve_replay_dates", return_value=dates), \
             patch.object(ie_mod, "load_replay_frames", return_value=(boundaries, actuals)), \
             patch.object(ie_mod, "build_X_from_raw", return_value=pd.DataFrame(np.zeros((24, 2)))), \
             patch.object(ie_mod, "validate_predict_data"):
            residuals = ie_mod.estimate_residuals(
                MagicMock(), model, 42, "target", ["A", "B"],
                [], 24, "2026-11-30", settings,
            )
        assert len(residuals) == 23
        assert np.all(residuals == 10.0)

    def test_insufficient_valid_days_returns_empty(self):
        dates = ["2026-10-01", "2026-10-02"]
        boundaries, actuals = _frames(dates, [100.0, 200.0])
        settings = {"replay_days": 30, "min_replay_days": 3}

        model = MagicMock(spec=["predict"])
        model.predict.side_effect = [
            np.full(24, 90.0),
            np.full(24, 180.0),
        ]

        with patch.object(ie_mod, "resolve_replay_dates", return_value=dates), \
             patch.object(ie_mod, "load_replay_frames", return_value=(boundaries, actuals)), \
             patch.object(ie_mod, "build_X_from_raw", return_value=pd.DataFrame(np.zeros((24, 2)))), \
             patch.object(ie_mod, "validate_predict_data"):
            residuals = ie_mod.estimate_residuals(
                MagicMock(), model, 42, "target", ["A", "B"],
                [], 24, "2026-11-30", settings,
            )
        assert residuals.size == 0

    def test_missing_boundary_day_is_skipped(self):
        dates = ["2026-10-01", "2026-10-02"]
        boundaries, actuals = _frames(["2026-10-02"], [200.0])
        settings = {"replay_days": 30, "min_replay_days": 1}

        model = MagicMock(spec=["predict"])
        model.predict.return_value = np.full(24, 180.0)

        with patch.object(ie_mod, "resolve_replay_dates", return_value=dates), \
             patch.object(ie_mod, "load_replay_frames", return_value=(boundaries, actuals)), \
             patch.object(ie_mod, "build_X_from_raw", return_value=pd.DataFrame(np.zeros((24, 2)))), \
             patch.object(ie_mod, "validate_predict_data"):
            residuals = ie_mod.estimate_residuals(
                MagicMock(), model, 42, "target", ["A", "B"],
                [], 24, "2026-11-30", settings,
            )
        assert len(residuals) == 24
        assert np.all(residuals == 20.0)
        assert model.predict.call_count == 1

    def test_no_replay_dates_returns_empty_without_predict(self):
        model = MagicMock(spec=["predict"])
        with patch.object(ie_mod, "resolve_replay_dates", return_value=[]):
            residuals = ie_mod.estimate_residuals(
                MagicMock(), model, 42, "target", ["A", "B"],
                [], 24, "2026-11-30", {"replay_days": 30, "min_replay_days": 7},
            )
        assert residuals.size == 0
        model.predict.assert_not_called()


class TestBuildInterval:
    def test_quantile_interval_is_ordered(self):
        y_pred = np.array([10.0, 20.0, 30.0])
        residuals = np.array([-2.0, 2.0, -1.0, 1.0])
        lower, upper = ie_mod.build_interval(y_pred, residuals, 0.05, 0.95)
        assert np.all(lower <= y_pred)
        assert np.all(upper >= y_pred)

    def test_empty_residuals_degrade_to_zero_width(self):
        y_pred = np.array([10.0, 20.0])
        lower, upper = ie_mod.build_interval(y_pred, np.array([]), 0.05, 0.95)
        np.testing.assert_array_equal(lower, y_pred)
        np.testing.assert_array_equal(upper, y_pred)
