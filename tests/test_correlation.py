# -*- coding: utf-8 -*-
"""Pearson 相关系数分析模块单元测试。"""

import pandas as pd
import numpy as np
import pytest
from datetime import date

from src.pipeline.features.correlation_features import (
    _melt_index_to_timeseries,
    _build_time_features,
    build_feature_matrix,
)
from src.db.data_rules import get_relevant_data_columns


class TestMeltIndexToTimeseries:

    def test_basic_melt(self):
        df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": [1.0, 2.0],
            "data0030": [1.1, 2.1],
        })
        s = _melt_index_to_timeseries(df, src_index_id=100, data_point=96)
        assert len(s) == 4
        assert s.name == 100
        assert ("2026-01-01", 0) in s.index
        assert ("2026-01-01", 1) in s.index

    def test_nan_values_kept(self):
        df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": [1.0],
            "data0030": [np.nan],
        })
        s = _melt_index_to_timeseries(df, src_index_id=100, data_point=96)
        assert len(s) == 2
        assert np.isnan(s.iloc[1])

    def test_48_point_columns(self):
        df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0030": [1.0],
            "data0100": [2.0],
        })
        s = _melt_index_to_timeseries(df, src_index_id=100, data_point=48)
        assert len(s) == 2
        assert ("2026-01-01", 0) in s.index
        assert ("2026-01-01", 1) in s.index

    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=["data_date", "data0015"])
        s = _melt_index_to_timeseries(df, src_index_id=100, data_point=96)
        assert len(s) == 0

    def test_string_values_converted(self):
        df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": ["1.5"],
        })
        s = _melt_index_to_timeseries(df, src_index_id=100, data_point=96)
        assert len(s) == 1
        assert s.iloc[0] == 1.5


class TestBuildTimeFeatures:

    def test_basic_time_features(self):
        datalist = [date(2026, 1, 5)]  # Monday
        df = _build_time_features(datalist, data_point=48)
        assert df.shape == (48, 3)
        assert "quarter" in df.columns
        assert "week" in df.columns
        assert "holiday" in df.columns
        assert df["quarter"].iloc[0] == 1
        assert df["quarter"].iloc[-1] == 48
        assert df["week"].iloc[0] == 1  # Monday
        assert df["holiday"].iloc[0] == 0

    def test_weekend_holiday(self):
        datalist = [date(2026, 1, 3)]  # Saturday
        df = _build_time_features(datalist, data_point=48)
        assert (df["holiday"] == 1).all()
        assert df["week"].iloc[0] == 6  # Saturday

    def test_multiple_days(self):
        datalist = [date(2026, 1, 1), date(2026, 1, 2)]
        df = _build_time_features(datalist, data_point=48)
        assert df.shape == (96, 3)


class TestBuildFeatureMatrix:

    def test_basic_matrix(self):
        cols96 = get_relevant_data_columns(96)
        dates = ["2026-01-01", "2026-01-02"]
        d1_data = {"data_date": dates}
        d2_data = {"data_date": dates}
        for i, col in enumerate(cols96):
            d1_data[col] = [float(i + 1), float(i + 100)]
            d2_data[col] = [float(i + 10) * 2, float(i + 200) * 2]
        d1 = pd.DataFrame(d1_data)
        d2 = pd.DataFrame(d2_data)
        datalist = [date(2026, 1, 1), date(2026, 1, 2)]
        matrix = build_feature_matrix(
            index_dfs={1: d1, 2: d2},
            datalist=datalist,
            data_point=96,
        )
        assert not matrix.empty
        assert 1 in matrix.columns
        assert 2 in matrix.columns
        assert "quarter" in matrix.columns
        assert "week" in matrix.columns
        assert "holiday" in matrix.columns
        assert len(matrix) == 192

    def test_empty_input(self):
        matrix = build_feature_matrix(
            index_dfs={},
            datalist=[date(2026, 1, 1)],
            data_point=96,
        )
        assert matrix.empty

    def test_nan_rows_dropped(self):
        cols96 = get_relevant_data_columns(96)
        dates = ["2026-01-01", "2026-01-02"]
        d1_data = {"data_date": dates}
        for col in cols96:
            d1_data[col] = [1.0, np.nan]
        d1 = pd.DataFrame(d1_data)
        datalist = [date(2026, 1, 1), date(2026, 1, 2)]
        matrix = build_feature_matrix(
            index_dfs={1: d1},
            datalist=datalist,
            data_point=96,
        )
        assert len(matrix) < 2 * 96

    def test_correlation_computable(self):
        """特征矩阵可以直接调用 corr() 计算 Pearson。"""
        cols96 = get_relevant_data_columns(96)
        dates = ["2026-01-01", "2026-01-02", "2026-01-03"]
        d1_data = {"data_date": dates}
        d2_data = {"data_date": dates}
        for i, col in enumerate(cols96):
            d1_data[col] = [float(i), float(i + 50), float(i + 100)]
            d2_data[col] = [float(i) * 2, float(i + 50) * 2, float(i + 100) * 2]
        d1 = pd.DataFrame(d1_data)
        d2 = pd.DataFrame(d2_data)
        datalist = [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3)]
        matrix = build_feature_matrix(
            index_dfs={1: d1, 2: d2},
            datalist=datalist,
            data_point=96,
        )
        corr = matrix.corr(method="pearson")
        assert corr.shape[0] == corr.shape[1]
        # 对角线 = 1
        for col in corr.columns:
            assert corr.loc[col, col] == pytest.approx(1.0)
