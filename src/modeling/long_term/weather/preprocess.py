# -*- coding: utf-8 -*-
"""Weather data cleaning and missing-value imputation.

Two pure transforms applied in the provider pipeline:

- ``clean_values``: physical-bound clamping / NaN-flagging + a night-irradiance
  rule, applied to per-city raw rows BEFORE city aggregation, so a bad city
  reading does not pollute the province mean.
- ``impute_hourly``: temporal + cross-date imputation, applied to the
  aggregated hourly frame AFTER aggregation, so columns are complete before
  cadence interpolation (``np.interp`` does not handle NaN).
"""
from __future__ import annotations

from typing import List

import pandas as pd

# Physical bounds per canonical variable role: (lo, hi). Values outside are
# set to NaN (then imputed); negatives of non-negative quantities are clamped
# to 0 first.
WEATHER_BOUNDS = {
    "irradiance": (0.0, 1300.0),   # W/m^2; clear-sky ~1000-1100
    "temperature": (-40.0, 55.0),  # deg C
    "wind_speed": (0.0, 75.0),     # m/s; hurricane ~75-90
    "wind_dir": (0.0, 360.0),      # degrees
    "precip": (0.0, 100.0),        # mm/h
}

# Variables that cannot be negative: clamp negatives to 0 before range check.
_CLAMP_ZERO = {"irradiance", "wind_speed", "precip"}

# Approx daylight hour window (05:00-20:00) for the night-irradiance rule.
_DAY_HOUR_LO = 5
_DAY_HOUR_HI = 20
_NIGHT_IRR_NOISE_MAX = 5.0  # small night irradiance <= this is moonlight/noise


def _hour_of(col: str) -> int:
    """``data0100`` -> 1, ``data2400`` -> 24."""
    return int(col[4:6])


def clean_values(df: pd.DataFrame, variable: str, hour_cols: List[str]) -> pd.DataFrame:
    """Apply physical bounds + night-irradiance rule to a per-city hourly frame.

    ``df`` contains the 24 ``hour_cols`` (numeric) plus grouping columns
    (city/data_date).  Returns a cleaned copy: out-of-range values become NaN
    (imputed later), negative non-negative quantities clamp to 0, and
    implausible night irradiance is zeroed or NaN-flagged.  Unknown variables
    are returned unchanged.
    """
    if variable not in WEATHER_BOUNDS:
        return df
    out = df.copy()
    lo, hi = WEATHER_BOUNDS[variable]
    clamp_zero = variable in _CLAMP_ZERO
    for c in hour_cols:
        if c not in out.columns:
            continue
        col = out[c]
        if clamp_zero:
            col = col.mask(col < 0, 0.0)
        col = col.mask((col < lo) | (col > hi))
        if variable == "irradiance":
            h = _hour_of(c)
            if h < _DAY_HOUR_LO or h > _DAY_HOUR_HI:
                # night: small positive -> 0 (noise); larger -> NaN (suspect)
                col = col.mask((col > 0) & (col <= _NIGHT_IRR_NOISE_MAX), 0.0)
                col = col.mask(col > _NIGHT_IRR_NOISE_MAX)
        out[c] = col
    return out


def impute_hourly(df: pd.DataFrame, value_cols: List[str]) -> pd.DataFrame:
    """Fill missing weather values in an aggregated hourly frame.

    For each value column, in priority order:

    1. within-day linear interpolation (``limit=2`` - no long-range guessing);
    2. cross-date same-hour mean (fills whole-hour / whole-day gaps using the
       diurnal pattern from other dates).

    A column that is entirely NaN stays NaN (caller handles).  Whole dates
    that have no rows at all never reach here - the provider returns them
    absent and the strategy falls back to mean3.
    """
    if df is None or df.empty:
        return df
    out = df.copy().sort_values(["data_date", "hour"]).reset_index(drop=True)
    cols = [c for c in value_cols if c in out.columns]
    for v in cols:
        out[v] = out.groupby("data_date")[v].transform(
            lambda s: s.interpolate(method="linear", limit=2)
        )
    for v in cols:
        if out[v].isna().any():
            out[v] = out[v].fillna(out.groupby("hour")[v].transform("mean"))
    return out