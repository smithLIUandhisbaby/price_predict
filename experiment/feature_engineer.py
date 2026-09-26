# -*- coding: utf-8 -*-
"""
FeatureEngineer — 特征工程工具集。

提供常用的时序特征工程方法，支持自定义特征注入。
所有方法接受长表格式 DataFrame (index_code | data_date | time_slot | value)
并返回添加了新特征指标的同格式 DataFrame。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    codes: List[str],
    lags: Optional[List[int]] = None,
    n_slots_per_day: int = 96,
) -> pd.DataFrame:
    """添加滞后特征 (lagged values)。

    为指定的指标添加 N 个时间步前的历史值作为新特征。

    Parameters
    ----------
    df : pd.DataFrame
        长表格式: index_code | data_date | time_slot | value
    codes : list[str]
        需要添加滞后特征的指标 code 列表。
    lags : list[int], optional
        滞后步长列表。默认 [1, 2, 4, 8, 24, 48, 96]。
    n_slots_per_day : int
        每天的时间点数 (24/48/96)。

    Returns
    -------
    pd.DataFrame
        添加了 lag_{code}_{lag} 特征的 DataFrame。
    """
    if lags is None:
        lags = [1, 2, 4, 8, 24, 48, 96]

    result = df.copy()
    existing_codes = set(df["index_code"].unique())
    available_codes = [c for c in codes if c in existing_codes]

    if not available_codes:
        return result

    for code in available_codes:
        code_data = df[df["index_code"] == code].copy()
        code_data = code_data.sort_values(["data_date", "time_slot"])

        for lag in lags:
            if lag >= len(code_data):
                continue

            lag_col = f"lag_{code}_{lag}"
            lagged = code_data[["data_date", "time_slot", "value"]].copy()
            lagged["value"] = lagged["value"].shift(lag)
            lagged["index_code"] = lag_col

            result = pd.concat([result, lagged], ignore_index=True)

    return result


def add_fourier_features(
    df: pd.DataFrame,
    n_slots: int = 96,
    periods: Optional[List[int]] = None,
) -> pd.DataFrame:
    """添加傅里叶时间周期特征。

    为每个时间步添加 sin/cos 周期编码，用于捕捉日内/周周期规律。

    Parameters
    ----------
    df : pd.DataFrame
        长表格式。
    n_slots : int
        每天的时间点数。
    periods : list[int], optional
        周期数。默认 [1, 2, 3, 4] (1天, 半天, 1/3天, 1/4天周期)。

    Returns
    -------
    pd.DataFrame
        添加了 fourier_{period}_{sin/cos} 特征的 DataFrame。
    """
    if periods is None:
        periods = [1, 2, 3, 4]

    result = df.copy()

    slot_series = df.groupby(["data_date"]).cumcount()

    for period in periods:
        sin_col = f"fourier_{period}_sin"
        cos_col = f"fourier_{period}_cos"

        omega = 2 * np.pi * period / n_slots
        sin_vals = np.sin(omega * slot_series)
        cos_vals = np.cos(omega * slot_series)

        for i, (idx, row) in enumerate(df.iterrows()):
            new_row_sin = {
                "index_code": sin_col,
                "data_date": row["data_date"],
                "time_slot": row["time_slot"],
                "value": sin_vals[i],
            }
            new_row_cos = {
                "index_code": cos_col,
                "data_date": row["data_date"],
                "time_slot": row["time_slot"],
                "value": cos_vals[i],
            }
            result = pd.concat(
                [result, pd.DataFrame([new_row_sin, new_row_cos])],
                ignore_index=True,
            )

    return result


def add_time_features(
    df: pd.DataFrame,
    n_slots: int = 96,
) -> pd.DataFrame:
    """添加时间特征 (小时、星期、是否周末)。

    Parameters
    ----------
    df : pd.DataFrame
        长表格式。
    n_slots : int
        每天的时间点数。

    Returns
    -------
    pd.DataFrame
        添加了 time_hour, time_dow, time_is_weekend 特征的 DataFrame。
    """
    result = df.copy()

    slot_col = df["time_slot"].astype(str)
    slot_map = {}
    for i, col in enumerate(sorted(df["time_slot"].unique())):
        slot_map[col] = i

    slot_idx = slot_col.map(slot_map)

    hour = (slot_idx * 24 / n_slots).astype(int)
    frac = (slot_idx * 24 / n_slots) % 1
    minute = (frac * 60).astype(int)

    for i, (_, row) in enumerate(df.iterrows()):
        date = pd.to_datetime(row["data_date"])
        dow = date.dayofweek
        is_weekend = 1 if dow >= 5 else 0

        features = [
            ("time_hour", float(hour.iloc[i])),
            ("time_dow", float(dow)),
            ("time_is_weekend", float(is_weekend)),
        ]

        for feat_name, feat_val in features:
            new_row = {
                "index_code": feat_name,
                "data_date": row["data_date"],
                "time_slot": row["time_slot"],
                "value": feat_val,
            }
            result = pd.concat([result, pd.DataFrame([new_row])], ignore_index=True)

    return result


def add_custom_feature(
    df: pd.DataFrame,
    feature_name: str,
    fn: Callable[[pd.DataFrame], pd.Series],
) -> pd.DataFrame:
    """注入自定义特征函数。

    Parameters
    ----------
    df : pd.DataFrame
        长表格式。
    feature_name : str
        新特征的 index_code。
    fn : callable
        函数签名: fn(df) -> pd.Series (与 df 行数相同)。
        返回的 Series 值会作为新特征的 value。

    Returns
    -------
    pd.DataFrame
        添加了自定义特征的 DataFrame。
    """
    result = df.copy()
    values = fn(df)

    if len(values) != len(df):
        raise ValueError(
            f"自定义特征函数返回长度 {len(values)} != 输入长度 {len(df)}"
        )

    new_rows = df[["data_date", "time_slot"]].copy()
    new_rows["index_code"] = feature_name
    new_rows["value"] = values.values if hasattr(values, "values") else list(values)

    result = pd.concat([result, new_rows], ignore_index=True)
    return result


def add_rolling_stats_features(
    df: pd.DataFrame,
    codes: List[str],
    windows: Optional[List[int]] = None,
    stats: Optional[List[str]] = None,
) -> pd.DataFrame:
    """添加滚动统计特征 (均值、标准差、最大最小值)。

    Parameters
    ----------
    df : pd.DataFrame
        长表格式。
    codes : list[str]
        需要添加滚动特征的指标 code。
    windows : list[int], optional
        滚动窗口大小 (时间步数)。默认 [4, 24, 96]。
    stats : list[str], optional
        统计量: "mean", "std", "min", "max", "median"。默认全部。

    Returns
    -------
    pd.DataFrame
    """
    if windows is None:
        windows = [4, 24, 96]
    if stats is None:
        stats = ["mean", "std", "min", "max"]

    result = df.copy()
    available_codes = [c for c in codes if c in df["index_code"].unique()]

    for code in available_codes:
        code_data = df[df["index_code"] == code].sort_values(["data_date", "time_slot"])

        for window in windows:
            for stat in stats:
                feat_name = f"rolling_{code}_{stat}_w{window}"
                grouped = code_data.groupby("data_date")

                stat_fn = {
                    "mean": lambda x: x.rolling(window, min_periods=1).mean(),
                    "std": lambda x: x.rolling(window, min_periods=1).std().fillna(0),
                    "min": lambda x: x.rolling(window, min_periods=1).min(),
                    "max": lambda x: x.rolling(window, min_periods=1).max(),
                    "median": lambda x: x.rolling(window, min_periods=1).median(),
                }.get(stat)

                if stat_fn is None:
                    continue

                values = grouped["value"].transform(stat_fn)

                new_rows = code_data[["data_date", "time_slot"]].copy()
                new_rows["index_code"] = feat_name
                new_rows["value"] = values.values

                result = pd.concat([result, new_rows], ignore_index=True)

    return result
