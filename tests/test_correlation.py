# -*- coding: utf-8 -*-
"""Pearson 相关系数分析模块单元测试。

``_align_and_flatten`` 仅使用 ``get_relevant_data_columns(data_point)``
返回的有效列。96 点默认不含 ``data0000``，因此测试均使用 ``data0015``
作为首列。
"""

import pandas as pd
import numpy as np
import pytest

from src.modeling.evaluation.correlation import _align_and_flatten, _build_panel


class TestAlignAndFlatten:
    """_align_and_flatten 函数测试 (默认 data_point=96)。"""

    def test_perfect_alignment(self):
        """完美对齐 - 同日期同数据。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": ["1.0", "2.0"],
            "data0030": ["1.1", "2.1"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": ["10.0", "20.0"],
            "data0030": ["10.1", "20.1"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 4
        assert len(f_arr) == 4
        assert t_arr[0] == 1.0
        assert f_arr[0] == 10.0

    def test_partial_date_overlap(self):
        """部分日期重叠。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "data0015": ["1.0", "2.0", "3.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-02", "2026-01-03", "2026-01-04"],
            "data0015": ["20.0", "30.0", "40.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 2
        assert len(f_arr) == 2
        assert list(t_arr) == [2.0, 3.0]
        assert list(f_arr) == [20.0, 30.0]

    def test_no_date_overlap(self):
        """无日期重叠。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": ["1.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-02-01"],
            "data0015": ["10.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 0
        assert len(f_arr) == 0

    def test_nan_in_target(self):
        """目标数据含 NaN - 应被丢弃。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": [np.nan, "2.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": ["10.0", "20.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 1
        assert len(f_arr) == 1
        assert t_arr[0] == 2.0
        assert f_arr[0] == 20.0

    def test_nan_in_feature(self):
        """特征数据含 NaN - 应被丢弃。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": ["1.0", "2.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": [np.nan, "20.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 1
        assert len(f_arr) == 1
        assert t_arr[0] == 2.0
        assert f_arr[0] == 20.0

    def test_misaligned_nan_positions(self):
        """NaN 位置不同 - 确保配对正确。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "data0015": ["1.0", np.nan, "3.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "data0015": [np.nan, "20.0", "30.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 1
        assert len(f_arr) == 1
        assert t_arr[0] == 3.0
        assert f_arr[0] == 30.0

    def test_multiple_data_columns(self):
        """多列数据展平。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": ["1.0"],
            "data0030": ["2.0"],
            "data0045": ["3.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": ["10.0"],
            "data0030": ["20.0"],
            "data0045": ["30.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 3
        assert len(f_arr) == 3
        assert list(t_arr) == [1.0, 2.0, 3.0]
        assert list(f_arr) == [10.0, 20.0, 30.0]

    def test_empty_dataframes(self):
        """空 DataFrame。"""
        target_df = pd.DataFrame(columns=["data_date", "data0015"])
        feature_df = pd.DataFrame(columns=["data_date", "data0015"])
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 0
        assert len(f_arr) == 0

    def test_string_values(self):
        """字符串数值 - 应被转换为数字。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": ["1.5"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": ["2.5"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 1
        assert len(f_arr) == 1
        assert t_arr[0] == 1.5
        assert f_arr[0] == 2.5

    def test_non_numeric_values(self):
        """非数值字符串 - 应被丢弃。"""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": ["abc", "2.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01", "2026-01-02"],
            "data0015": ["10.0", "20.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df)
        assert len(t_arr) == 1
        assert len(f_arr) == 1
        assert t_arr[0] == 2.0
        assert f_arr[0] == 20.0


class TestAlignAndFlattenDataPoint:
    """显式传入 data_point 时的过滤行为。"""

    def test_48_point_filters_data0015(self):
        """data_point=48: data0015 不在有效列内, 应被忽略."""
        # 48 点首列 = data0030. data0015 应被丢弃即使有值.
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": ["99.9"],   # 不该被纳入
            "data0030": ["1.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0015": ["88.8"],
            "data0030": ["10.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df, data_point=48)
        assert len(t_arr) == 1
        assert t_arr[0] == 1.0
        assert f_arr[0] == 10.0

    def test_24_point_filters_lower_resolution(self):
        """data_point=24: 仅 data0100/data0200/... 被纳入."""
        target_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0030": ["99.9"],   # 不在 24 点有效列
            "data0100": ["1.0"],
        })
        feature_df = pd.DataFrame({
            "data_date": ["2026-01-01"],
            "data0030": ["88.8"],
            "data0100": ["10.0"],
        })
        t_arr, f_arr = _align_and_flatten(target_df, feature_df, data_point=24)
        assert len(t_arr) == 1
        assert t_arr[0] == 1.0
        assert f_arr[0] == 10.0


class TestBuildPanel:
    """_build_panel: n 个宽表 → (date,slot)×n 长表（用于 DataFrame.corr）。"""

    def _wide(self, dates, slot_values):
        """slot_values: {data0015: [v1, v2, ...], ...}"""
        return pd.DataFrame({"data_date": dates, **slot_values})

    def test_panel_shape_for_two_indices(self):
        """2 indices × 2 dates × 96 slots → 192 行 × 2 列（src_id 为列）."""
        d1 = self._wide(
            ["2026-01-01", "2026-01-02"],
            {"data0015": ["1.0", "2.0"], "data0030": ["1.1", "2.1"]},
        )
        d2 = self._wide(
            ["2026-01-01", "2026-01-02"],
            {"data0015": ["10.0", "20.0"], "data0030": ["10.1", "20.1"]},
        )
        panel = _build_panel({101: d1, 202: d2}, data_point=96)
        # 2 dates × 2 non-null slots = 4 rows; 2 cols
        assert panel.shape == (4, 2)
        assert sorted(panel.columns.tolist()) == [101, 202]

    def test_nxn_correlation_with_three_indices(self):
        """3 indices → 3×3 矩阵, 对角线为 1.0, 完全正相关 r=1.0."""
        dates = ["2026-01-01", "2026-01-02"]
        slots = {f"data{h:02d}{m:02d}": ["1.0", "2.0"]
                 for h in [0] for m in [15, 30]}
        d1 = self._wide(dates, {k: v for k, v in slots.items()})
        d2 = self._wide(dates, {k: [str(float(x) * 2) for x in v]
                                for k, v in slots.items()})
        d3 = self._wide(dates, {k: [str(-float(x)) for x in v]
                                for k, v in slots.items()})
        panel = _build_panel({1: d1, 2: d2, 3: d3}, data_point=96)
        corr = panel.corr(method="pearson", min_periods=2)
        assert corr.shape == (3, 3)
        # diagonal = 1
        assert corr.loc[1, 1] == pytest.approx(1.0)
        assert corr.loc[2, 2] == pytest.approx(1.0)
        assert corr.loc[3, 3] == pytest.approx(1.0)
        # 1 vs 2 scale-multiple → r = 1
        assert corr.loc[1, 2] == pytest.approx(1.0)
        # 1 vs 3 sign-flip → r = -1
        assert corr.loc[1, 3] == pytest.approx(-1.0)
        # symmetry
        assert corr.loc[2, 1] == pytest.approx(corr.loc[1, 2])

    def test_empty_input_returns_empty_panel(self):
        assert _build_panel({}, data_point=96).empty

    def test_skips_empty_dataframes(self):
        """空 df 应被跳过, 不影响其他列."""
        empty = pd.DataFrame(columns=["data_date", "data0015"])
        good = self._wide(["2026-01-01"], {"data0015": ["1.0"]})
        panel = _build_panel({1: empty, 2: good}, data_point=96)
        assert panel.shape[1] == 1
        assert panel.columns.tolist() == [2]
