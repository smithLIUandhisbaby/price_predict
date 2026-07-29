# -*- coding: utf-8 -*-
"""Tests for the PostgreSQL backend behind ``src.db.operations``,
especially null-normalisation."""
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.db.pg_backend import _normalise_db_nulls, execute_values, insert_dataframe, delete_and_insert


class TestNormaliseDbNulls:
    """_normalise_db_nulls converts pandas missing values to None."""

    def test_np_nan_becomes_none(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        safe = _normalise_db_nulls(df)
        assert safe.iloc[1]["a"] is None

    def test_pd_na_becomes_none(self):
        df = pd.DataFrame({"a": pd.array([1, pd.NA, 3])})
        safe = _normalise_db_nulls(df)
        assert safe.iloc[1]["a"] is None

    def test_no_nan_passthrough(self):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        safe = _normalise_db_nulls(df)
        assert safe.iloc[0]["a"] == 1.0
        assert safe.iloc[2]["a"] == 3.0

    def test_wide_detail_columns(self):
        """Simulate training_detail with np.nan in unused columns."""
        data = {"data0015": [np.nan, np.nan], "data0030": [100.0, 200.0]}
        df = pd.DataFrame(data)
        safe = _normalise_db_nulls(df)
        assert safe.iloc[0]["data0015"] is None
        assert safe.iloc[0]["data0030"] == 100.0


class TestExecuteValuesNulls:
    """execute_values must pass None for missing values, not nan."""

    def test_nan_converted_before_psy_execute(self):
        df = pd.DataFrame({"val": [1.0, np.nan]})
        mock_conn = MagicMock()
        with patch("src.db.pg_backend.psy_execute_values") as mock_psy:
            execute_values(mock_conn, df, "test_table")
            call_tuples = mock_psy.call_args[0][2]
            # second row value should be None, not np.nan
            assert call_tuples[1][0] is None


class TestInsertDataframeNulls:
    """insert_dataframe must pass None for missing values."""

    def test_nan_converted(self):
        df = pd.DataFrame({"val": [np.nan, 2.0]})
        mock_conn = MagicMock()
        with patch("src.db.pg_backend.psy_execute_values") as mock_psy:
            insert_dataframe(mock_conn, df, "test_table")
            call_tuples = mock_psy.call_args[0][2]
            assert call_tuples[0][0] is None
            assert call_tuples[1][0] == 2.0


class TestDeleteAndInsertNulls:
    """delete_and_insert must pass None for missing values."""

    def test_nan_converted(self):
        df = pd.DataFrame({"val": [np.nan, 2.0]})
        mock_conn = MagicMock()
        with patch("src.db.pg_backend.psy_execute_values") as mock_psy:
            delete_and_insert(mock_conn, df, "test_table", "1=1")
            call_tuples = mock_psy.call_args[0][2]
            assert call_tuples[0][0] is None
            assert call_tuples[1][0] == 2.0
