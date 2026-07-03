# -*- coding: utf-8 -*-
"""数据清洗模块单元测试"""

import pandas as pd
import numpy as np
import pytest

from src.pipeline.data.cleaner import (
    _clean_forward_fill,
    _count_bfill_needed,
)


class TestCleanForwardFill:
    """_clean_forward_fill 函数测试"""

    def test_no_missing(self):
        """无缺失值时保持原值"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": "1.0", "b": "2.0", "c": "3.0"})
        result = _clean_forward_fill(row, data_cols)
        assert result["a"] == "1.0"
        assert result["b"] == "2.0"
        assert result["c"] == "3.0"

    def test_partial_nan_fills_forward(self):
        """中间缺失值用前值填充"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": "1.0", "b": np.nan, "c": "3.0"})
        result = _clean_forward_fill(row, data_cols)
        assert result["a"] == "1.0"
        assert result["b"] == "1.0"  # 被前值填充
        assert result["c"] == "3.0"

    def test_leading_nan_preserved(self):
        """行首连续 NaN 保持原样 (None)"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": np.nan, "b": "2.0", "c": "3.0"})
        result = _clean_forward_fill(row, data_cols)
        assert pd.isna(result["a"])  # 保持 NaN
        assert result["b"] == "2.0"
        assert result["c"] == "3.0"

    def test_all_nan_preserved(self):
        """全 NaN 行保持原样"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": np.nan, "b": np.nan, "c": np.nan})
        result = _clean_forward_fill(row, data_cols)
        assert pd.isna(result["a"])
        assert pd.isna(result["b"])
        assert pd.isna(result["c"])

    def test_multiple_gaps(self):
        """多个间隔缺失值"""
        data_cols = ["a", "b", "c", "d", "e"]
        row = pd.Series({"a": "1.0", "b": np.nan, "c": np.nan, "d": "4.0", "e": np.nan})
        result = _clean_forward_fill(row, data_cols)
        assert result["a"] == "1.0"
        assert result["b"] == "1.0"
        assert result["c"] == "1.0"
        assert result["d"] == "4.0"
        assert result["e"] == "4.0"

    def test_leading_nan_then_fill(self):
        """行首 NaN 后面的缺失用第一个有效值填充"""
        data_cols = ["a", "b", "c", "d"]
        row = pd.Series({"a": np.nan, "b": np.nan, "c": "3.0", "d": np.nan})
        result = _clean_forward_fill(row, data_cols)
        assert pd.isna(result["a"])
        assert pd.isna(result["b"])
        assert result["c"] == "3.0"
        assert result["d"] == "3.0"


class TestCountBfillNeeded:
    """_count_bfill_needed 函数测试"""

    def test_no_leading_nan(self):
        """无行首 NaN"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": "1.0", "b": "2.0", "c": "3.0"})
        assert _count_bfill_needed(row, data_cols) == 0

    def test_one_leading_nan(self):
        """1 个行首 NaN"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": np.nan, "b": "2.0", "c": "3.0"})
        assert _count_bfill_needed(row, data_cols) == 1

    def test_two_leading_nan(self):
        """2 个行首 NaN"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": np.nan, "b": np.nan, "c": "3.0"})
        assert _count_bfill_needed(row, data_cols) == 2

    def test_all_nan(self):
        """全 NaN"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": np.nan, "b": np.nan, "c": np.nan})
        assert _count_bfill_needed(row, data_cols) == 3

    def test_middle_nan_not_counted(self):
        """中间 NaN 不计入"""
        data_cols = ["a", "b", "c"]
        row = pd.Series({"a": "1.0", "b": np.nan, "c": "3.0"})
        assert _count_bfill_needed(row, data_cols) == 0


class TestFetchSqlSourceFilter:
    """_build_fetch_sql 必须只读取 source IS NULL 的真实值行."""

    def test_fetch_sql_filters_source_is_null(self):
        from src.pipeline.data.cleaner import _build_fetch_sql
        sql = _build_fetch_sql(
            ["idx1"],
            [{"startDate": "2026-01-01", "endDate": "2026-01-31"}],
        )
        assert "source IS NULL" in sql
        assert "biz_price_model_original_data" in sql
