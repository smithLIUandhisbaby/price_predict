# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import pytest

from src.modeling.long_term.weather.transform import (
    align_cadence,
    build_features,
    slot_hour,
)


def test_slot_hour():
    assert slot_hour("data0130") == 1.5
    assert slot_hour("data2400") == 24.0
    assert slot_hour("data0015") == 0.25
    assert slot_hour("data0100") == 1.0


def _hourly_df(date="2026-07-11"):
    return pd.DataFrame(
        [
            {
                "data_date": date,
                "hour": h,
                "irradiance": float(h * 10),
                "temperature": float(h),
            }
            for h in range(1, 25)
        ]
    )


def test_align_cadence_48():
    out = align_cadence(_hourly_df(), 48)
    assert len(out) == 48
    assert out.iloc[0]["slot"] == "data0030"
    assert out.iloc[-1]["slot"] == "data2400"
    # hour 0.5 clamps to hour-1 anchor via np.interp -> irradiance 10.0
    assert out.iloc[0]["irradiance"] == pytest.approx(10.0)
    # hour 1.0 -> 10.0 ; hour 1.5 -> interp(10, 20) = 15.0
    assert out.iloc[1]["irradiance"] == pytest.approx(10.0)
    assert out.iloc[2]["irradiance"] == pytest.approx(15.0)


def test_align_cadence_96():
    out = align_cadence(_hourly_df(), 96)
    assert len(out) == 96
    assert out.iloc[0]["slot"] == "data0015"
    assert out.iloc[-1]["slot"] == "data2400"


def test_build_features_shape():
    df = align_cadence(_hourly_df(), 48)
    X = build_features(df, ["irradiance", "temperature"])
    assert X.shape == (48, 4)  # 2 vars + sin(hour) + cos(hour)


def test_build_features_missing_column_raises():
    df = align_cadence(_hourly_df(), 48).drop(columns=["temperature"])
    with pytest.raises(ValueError):
        build_features(df, ["irradiance", "temperature"])