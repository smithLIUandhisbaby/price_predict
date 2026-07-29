# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import pytest

from src.modeling.long_term.weather.preprocess import clean_values, impute_hourly

_HOUR_COLS = [f"data{h:02d}00" for h in range(1, 25)]


def _row(city, date, values):
    rec = {"city": city, "data_date": date}
    for h in range(1, 25):
        rec[f"data{h:02d}00"] = values.get(h, np.nan)
    return rec


def _df(rows):
    return pd.DataFrame(rows)


# ---------- clean_values ----------

def test_irradiance_negative_clamped_to_zero():
    df = _df([_row("杭州市", "2026-07-11", {12: -5.0, 13: 300.0})])
    out = clean_values(df, "irradiance", _HOUR_COLS)
    assert out.loc[0, "data1200"] == 0.0
    assert out.loc[0, "data1300"] == 300.0


def test_irradiance_above_bound_becomes_nan():
    df = _df([_row("杭州市", "2026-07-11", {12: 1500.0})])
    out = clean_values(df, "irradiance", _HOUR_COLS)
    assert pd.isna(out.loc[0, "data1200"])


def test_irradiance_night_small_zeroed_large_nan():
    df = _df([_row("杭州市", "2026-07-11", {3: 3.0, 4: 50.0})])
    out = clean_values(df, "irradiance", _HOUR_COLS)
    assert out.loc[0, "data0300"] == 0.0
    assert pd.isna(out.loc[0, "data0400"])


def test_irradiance_day_kept():
    df = _df([_row("杭州市", "2026-07-11", {12: 800.0, 15: 0.0})])
    out = clean_values(df, "irradiance", _HOUR_COLS)
    assert out.loc[0, "data1200"] == 800.0
    assert out.loc[0, "data1500"] == 0.0


def test_wind_speed_negative_zero_above_bound_nan():
    df = _df([_row("杭州市", "2026-07-11", {10: -3.0, 11: 100.0, 12: 6.0})])
    out = clean_values(df, "wind_speed", _HOUR_COLS)
    assert out.loc[0, "data1000"] == 0.0
    assert pd.isna(out.loc[0, "data1100"])
    assert out.loc[0, "data1200"] == 6.0


def test_temperature_out_of_range_nan_valid_kept():
    df = _df([_row("杭州市", "2026-07-11", {10: -60.0, 11: 30.0, 12: 99.0})])
    out = clean_values(df, "temperature", _HOUR_COLS)
    assert pd.isna(out.loc[0, "data1000"])
    assert out.loc[0, "data1100"] == 30.0
    assert pd.isna(out.loc[0, "data1200"])


def test_unknown_variable_unchanged():
    df = _df([_row("杭州市", "2026-07-11", {12: 9999.0})])
    out = clean_values(df, "unknown_var", _HOUR_COLS)
    assert out.loc[0, "data1200"] == 9999.0


# ---------- impute_hourly ----------

def _hourly(rows):
    return pd.DataFrame(rows, columns=["data_date", "hour", "v"])


def test_impute_single_gap_linear():
    df = _hourly([("2026-07-11", 1, 10.0), ("2026-07-11", 2, np.nan), ("2026-07-11", 3, 30.0)])
    out = impute_hourly(df, ["v"])
    assert out.loc[1, "v"] == pytest.approx(20.0)


def test_impute_whole_date_via_same_hour_mean():
    # date2 entirely missing (hours 1-3 NaN) -> interp has no neighbours ->
    # cross-date same-hour mean fills each hour from date1/date3.
    df = _hourly([
        ("2026-07-10", 1, 10.0), ("2026-07-10", 2, 20.0), ("2026-07-10", 3, 30.0),
        ("2026-07-11", 1, np.nan), ("2026-07-11", 2, np.nan), ("2026-07-11", 3, np.nan),
        ("2026-07-12", 1, 14.0), ("2026-07-12", 2, 26.0), ("2026-07-12", 3, 36.0),
    ])
    out = impute_hourly(df, ["v"])
    assert out.loc[4, "v"] == pytest.approx(23.0)  # hour2: (20+26)/2
    assert out.loc[3, "v"] == pytest.approx(12.0)  # hour1: (10+14)/2


def test_impute_all_nan_column_stays_nan():
    df = _hourly([("2026-07-11", 1, np.nan), ("2026-07-11", 2, np.nan)])
    out = impute_hourly(df, ["v"])
    assert out["v"].isna().all()