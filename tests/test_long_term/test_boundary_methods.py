# -*- coding: utf-8 -*-
"""Tests for mid/long-term boundary mathematical methods."""

import numpy as np
import pandas as pd

from src.modeling.long_term.boundary_methods import (
    compute_boundary_curve,
    fill_curve_nans,
    mean_last_n,
    median_last_n,
    same_weekday_mean,
    weighted_mean3,
)


DATA_COLS = ["data0015", "data0030", "data0045"]


def _history(rows):
    return pd.DataFrame(rows, columns=["data_date", *DATA_COLS])


def test_mean_last_3_pointwise_average():
    hist = _history([
        ["2026-01-01", 1, 10, 100],
        ["2026-01-02", 2, 20, 200],
        ["2026-01-03", 3, 30, 300],
        ["2026-01-04", 4, 40, 400],
    ])
    out = mean_last_n(hist, DATA_COLS, 3)
    np.testing.assert_allclose(out, [3, 30, 300])


def test_weighted_mean3_uses_recent_day_highest_weight():
    hist = _history([
        ["2026-01-01", 10, 10, 10],
        ["2026-01-02", 20, 20, 20],
        ["2026-01-03", 30, 30, 30],
    ])
    out = weighted_mean3(hist, DATA_COLS)
    np.testing.assert_allclose(out, [23, 23, 23])


def test_median_last_7_is_robust_to_outlier():
    hist = _history([
        ["2026-01-01", 10, 10, 10],
        ["2026-01-02", 11, 11, 11],
        ["2026-01-03", 12, 12, 12],
        ["2026-01-04", 999, 999, 999],
    ])
    out = median_last_n(hist, DATA_COLS, 7)
    np.testing.assert_allclose(out, [11.5, 11.5, 11.5])


def test_same_weekday_mean_selects_matching_weekday():
    hist = _history([
        ["2026-01-05", 10, 10, 10],  # Monday
        ["2026-01-06", 99, 99, 99],
        ["2026-01-12", 20, 20, 20],  # Monday
        ["2026-01-13", 88, 88, 88],
    ])
    out = same_weekday_mean(hist, "2026-01-19", DATA_COLS)
    np.testing.assert_allclose(out, [15, 15, 15])


def test_fill_curve_nans_uses_horizontal_then_history_mean():
    values = np.array([np.nan, 2.0, np.nan])
    hist = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = fill_curve_nans(values, hist)
    np.testing.assert_allclose(out, [2.0, 2.0, 2.0])


def test_compute_boundary_curve_falls_back_to_mean7():
    hist = _history([
        ["2026-01-01", 1, 1, 1],
        ["2026-01-02", 2, 2, 2],
    ])
    pred = compute_boundary_curve(
        hist, "2026-01-05", DATA_COLS,
        method="weighted_mean3", fallback_method="mean7",
    )
    assert pred is not None
    assert pred.method_used == "mean7"
    np.testing.assert_allclose(pred.curve, [1.5, 1.5, 1.5])
