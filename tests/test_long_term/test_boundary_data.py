# -*- coding: utf-8 -*-
"""Tests for boundary data helpers."""

import numpy as np
import pandas as pd

from src.modeling.long_term.boundary_data import normalize_history, series_from_curve


DATA_COLS = ["data0015", "data0030", "data0045"]


def test_normalize_history_sorts_converts_and_fills():
    raw = pd.DataFrame([
        {"index_code": "A", "data_date": "2026-01-03", "data0015": "1", "data0030": None, "data0045": "3"},
        {"index_code": "A", "data_date": "2026-01-02", "data0015": None, "data0030": "2", "data0045": None},
    ])
    out = normalize_history(raw, DATA_COLS)
    assert [d.strftime("%Y-%m-%d") for d in out["data_date"]] == ["2026-01-02", "2026-01-03"]
    assert out[DATA_COLS].isna().sum().sum() == 0
    # Cross-day same-point mean fills first: data0015=1, data0030=2, data0045=3
    np.testing.assert_allclose(out.iloc[0][DATA_COLS].astype(float).to_numpy(), [1, 2, 3])
    np.testing.assert_allclose(out.iloc[1][DATA_COLS].astype(float).to_numpy(), [1, 2, 3])


def test_series_from_curve_builds_write_row():
    row = series_from_curve(
        model_id=42,
        target_date="2026-05-25",
        predict_date="2026-05-23",
        index_code="ZJ_PU_djycjjkj_a",
        curve=np.array([1.0, np.nan, 3.0]),
        data_cols=DATA_COLS,
    )
    assert row["model_id"] == 42
    assert row["data_date"] == "2026-05-25"
    assert row["predict_date"] == "2026-05-23"
    assert row["index_code"] == "ZJ_PU_djycjjkj_a"
    assert row["data0015"] == 1.0
    assert row["data0030"] is None
    assert row["data0045"] == 3.0
