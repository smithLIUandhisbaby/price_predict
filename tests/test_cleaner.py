# -*- coding: utf-8 -*-
"""数据清洗模块单元测试"""

import pytest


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
