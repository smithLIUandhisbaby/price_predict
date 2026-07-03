# -*- coding: utf-8 -*-
"""Unit tests for ``src.modeling.correction.stat_mean3``."""

import numpy as np

from src.modeling.correction.stat_mean3 import compute_stat_mean3_correction


class TestStatMean3Algorithm:
    """Algorithm contract checks for the per-slot mean-error corrector."""

    def test_three_days_full_history(self):
        """Three clean history days → mean of three per-slot errors is added."""
        forecast = np.array([100.0, 200.0, 300.0])
        # actual - forecast per day:
        #   day -1: [+10, +20, +30]
        #   day -2: [+0,  +10, +20]
        #   day -3: [-10, +0,  +10]
        # per-slot mean: [0, 10, 20]
        history = [
            (np.array([90.0, 180.0, 270.0]),  np.array([100.0, 200.0, 300.0])),
            (np.array([95.0, 190.0, 280.0]),  np.array([95.0, 200.0, 300.0])),
            (np.array([110.0, 200.0, 290.0]), np.array([100.0, 200.0, 300.0])),
        ]
        corrected = compute_stat_mean3_correction(forecast, history)
        np.testing.assert_array_almost_equal(corrected, [100.0, 210.0, 320.0])

    def test_two_days_history(self):
        """Falls back to averaging only the days that are present."""
        forecast = np.array([100.0, 200.0])
        # errors: [+10, +20] and [+30, +40] → mean [20, 30]
        history = [
            (np.array([90.0, 180.0]),  np.array([100.0, 200.0])),
            (np.array([70.0, 160.0]),  np.array([100.0, 200.0])),
        ]
        corrected = compute_stat_mean3_correction(forecast, history)
        np.testing.assert_array_almost_equal(corrected, [120.0, 230.0])

    def test_one_day_history(self):
        forecast = np.array([100.0, 200.0])
        history = [(np.array([90.0, 195.0]),  np.array([100.0, 200.0]))]
        corrected = compute_stat_mean3_correction(forecast, history)
        np.testing.assert_array_almost_equal(corrected, [110.0, 205.0])

    def test_no_history_returns_forecast_unchanged(self):
        """Documented '无历史数据则不修正' rule — no fabrication."""
        forecast = np.array([100.0, 200.0, 300.0])
        corrected = compute_stat_mean3_correction(forecast, [])
        np.testing.assert_array_equal(corrected, forecast)
        # Must be a copy — caller shouldn't accidentally mutate the input
        assert corrected is not forecast

    def test_per_slot_nan_in_history_does_not_kill_other_slots(self):
        """A NaN at slot t for one day excludes that day at slot t only."""
        forecast = np.array([100.0, 200.0, 300.0])
        # Day -1 has NaN at slot 1. Day -2 is clean.
        # Slot 0: avg(+10, +20) = +15
        # Slot 1: avg(+30) = +30 (day -1 excluded)
        # Slot 2: avg(+50, +60) = +55
        history = [
            (np.array([90.0, np.nan, 250.0]), np.array([100.0, 230.0, 300.0])),
            (np.array([80.0, 170.0,  240.0]), np.array([100.0, 200.0, 300.0])),
        ]
        corrected = compute_stat_mean3_correction(forecast, history)
        np.testing.assert_array_almost_equal(corrected, [115.0, 230.0, 355.0])

    def test_all_history_nan_at_slot_keeps_forecast_at_that_slot(self):
        forecast = np.array([100.0, 200.0])
        history = [
            (np.array([90.0, np.nan]), np.array([100.0, np.nan])),
        ]
        # Slot 1: no valid error → correction 0 → forecast unchanged
        corrected = compute_stat_mean3_correction(forecast, history)
        np.testing.assert_array_almost_equal(corrected, [110.0, 200.0])

    def test_shape_mismatch_raises(self):
        forecast = np.array([1.0, 2.0, 3.0])
        history = [(np.array([1.0, 2.0]), np.array([1.0, 2.0]))]
        import pytest
        with pytest.raises(ValueError):
            compute_stat_mean3_correction(forecast, history)
