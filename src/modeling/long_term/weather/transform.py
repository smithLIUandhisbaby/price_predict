"""Pure transforms: cadence alignment and feature building.

Deliberately pure (no DB, no config) so they are unit-testable in isolation
and reusable by both training and prediction.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.db.data_rules import get_relevant_data_columns


def slot_hour(slot: str) -> float:
    """Decode a ``dataHHMM`` slot name to its decimal hour.

    ``data0130`` -> 1.5, ``data2400`` -> 24.0, ``data0015`` -> 0.25.
    """
    hh = int(slot[4:6])
    mm = int(slot[6:8])
    return hh + mm / 60.0


def align_cadence(hourly_df: pd.DataFrame, data_point: int) -> pd.DataFrame:
    """Interpolate hourly weather (hours 1..24) to the target cadence.

    ``hourly_df`` columns: ``data_date`` (str), ``hour`` (int 1..24), then one
    float column per weather variable.  Returns one row per
    ``(data_date, slot)`` for the slots of ``data_point``, with a ``slot``
    column (``dataXXXX``), a float ``hour`` column, and the interpolated
    variable columns.  Query hours outside ``[1, 24]`` (e.g. the 00:30 slot)
    clamp to the nearest endpoint via ``np.interp`` - correct for night
    weather where irradiance is ~0 and temperature is smooth.
    """
    slots = get_relevant_data_columns(data_point)
    query_hours = np.array([slot_hour(s) for s in slots], dtype=float)
    anchor_hours = np.arange(1, 25, dtype=float)
    var_cols = [c for c in hourly_df.columns if c not in ("data_date", "hour")]

    out_rows: List[dict] = []
    for date, grp in hourly_df.groupby("data_date", sort=False):
        grp = grp.set_index("hour").reindex(range(1, 25))
        per_var = {}
        for v in var_cols:
            anchor_vals = grp[v].to_numpy(dtype=float)
            per_var[v] = np.interp(query_hours, anchor_hours, anchor_vals)
        for i, s in enumerate(slots):
            rec = {"data_date": date, "slot": s, "hour": float(query_hours[i])}
            for v in var_cols:
                rec[v] = float(per_var[v][i])
            out_rows.append(rec)
    return pd.DataFrame(out_rows, columns=["data_date", "slot", "hour"] + var_cols)


def build_features(df: pd.DataFrame, columns: List[str], strict: bool = True) -> np.ndarray:
    """Build the model feature matrix from a weather frame.

    Features = the given weather ``columns`` (in order) + sin/cos(hour).  In
    ``strict`` mode (training) a missing column raises; in non-strict mode
    (prediction) missing columns become NaN, which LightGBM handles natively
    (e.g. a city absent from a future forecast).
    """
    missing = [c for c in columns if c not in df.columns]
    if strict and missing:
        raise ValueError(f"build_features: missing weather columns {missing}")
    sub = df[columns] if not missing else df.reindex(columns=columns)
    h = df["hour"].to_numpy(dtype=float)
    feats = [sub[c].to_numpy(dtype=float) for c in columns]
    feats.append(np.sin(2.0 * np.pi * h / 24.0))
    feats.append(np.cos(2.0 * np.pi * h / 24.0))
    return np.column_stack(feats)