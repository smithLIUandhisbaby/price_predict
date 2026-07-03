# -*- coding: utf-8 -*-
"""Data helpers for mid/long-term boundary indicator prediction."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.db.operations import query_to_dataframe
from src.db.schema import TABLE_ORIGINAL


def _date_str(d: datetime) -> str:
    return d.strftime("%Y-%m-%d")


def load_history_rows(
    conn,
    index_code: str,
    cutoff_date: str,
    lookback_days: int,
    data_cols: List[str],
) -> pd.DataFrame:
    """Load historical rows for one indicator up to *cutoff_date*.

    Source priority is handled by ``DISTINCT ON``: real upstream rows
    (``source IS NULL``) are preferred over cleaned rows (``source = 1``) for
    the same ``(index_code, data_date)``.
    """
    cutoff = datetime.strptime(cutoff_date, "%Y-%m-%d")
    start_date = _date_str(cutoff - timedelta(days=lookback_days))
    cols_str = ", ".join(data_cols)
    sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               index_code, data_date, data_point, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code = '{index_code}'
          AND data_date BETWEEN '{start_date}' AND '{cutoff_date}'
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date, source NULLS FIRST
    """
    return query_to_dataframe(conn, sql)


def normalize_history(history_df: pd.DataFrame, data_cols: List[str]) -> pd.DataFrame:
    """Sort and convert history rows to numeric, filling partial missing points."""
    if history_df is None or history_df.empty:
        return pd.DataFrame(columns=["index_code", "data_date", "data_point", *data_cols])

    df = history_df.copy()
    if "data_date" in df.columns:
        df["data_date"] = pd.to_datetime(df["data_date"])
        df = df.sort_values("data_date")

    for col in data_cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill strategy: prefer cross-day same-point mean over horizontal ffill.
    # For electricity curves, a missing 15-min slot filled by cross-day average
    # at the same time point is more realistic than copying an adjacent slot's
    # value (which would create flat synthetic segments).
    # Step 1: fill gaps using historical same-point mean across days.
    col_means = df[data_cols].mean(axis=0, skipna=True)
    df[data_cols] = df[data_cols].fillna(col_means)

    # Step 2: horizontal ffill/bfill as last resort for any remaining NaN
    # (e.g. a column where ALL rows were NaN, so col_means is also NaN).
    df[data_cols] = df[data_cols].ffill(axis=1).bfill(axis=1)

    return df


def series_from_curve(
    model_id: int,
    target_date: str,
    predict_date: str,
    index_code: str,
    curve,
    data_cols: List[str],
) -> pd.Series:
    """Build one wide-table row for ``biz_price_model_predict_daily_long_detail``."""
    values = np.asarray(curve, dtype=float).reshape(-1)
    row: Dict[str, Any] = {
        "model_id": model_id,
        "data_date": target_date,
        "predict_date": predict_date,
        "index_code": index_code,
    }
    for i, col in enumerate(data_cols):
        if i >= len(values) or np.isnan(values[i]):
            row[col] = None
        else:
            row[col] = float(values[i])
    return pd.Series(row)
