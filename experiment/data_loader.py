# -*- coding: utf-8 -*-
"""
DataLoader — 本地数据加载器。

支持两种格式：
- wide: 宽表格式，与工程数据库格式一致 (96列 data0015..data2400)
- long: 长表格式，通用格式 (index_code, data_date, time_slot, value)

统一输出为内部标准格式：index_code | data_date | time_slot | value
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _get_all_columns() -> List[str]:
    """返回完整的 96 列名 (data0015..data2400)。"""
    cols = []
    for h in range(0, 25):
        for m in (15, 30, 45):
            if h == 0 and m < 15:
                continue
            cols.append(f"data{h:02d}{m:02d}")
    cols.append("data2400")
    return cols


def _get_relevant_columns(data_point: int) -> List[str]:
    """根据 data_point 返回对应的列子集。"""
    all_cols = _get_all_columns()
    if data_point == 96:
        return all_cols
    elif data_point == 48:
        return all_cols[1::2]
    elif data_point == 24:
        return all_cols[3::4]
    else:
        return all_cols


def load_wide_csv(
    path: str,
    data_point: int = 96,
    source_priority: bool = True,
) -> pd.DataFrame:
    """加载宽表格式 CSV 文件。

    Parameters
    ----------
    path : str
        CSV 文件路径。
    data_point : int
        数据点数量 (24/48/96)，默认 96。
    source_priority : bool
        是否按 source 优先级去重 (source IS NULL 优先)。

    Returns
    -------
    pd.DataFrame
        长表格式: index_code | data_date | time_slot | value
    """
    df = pd.read_csv(path, encoding="utf-8")

    all_cols = _get_all_columns()
    existing_data_cols = [c for c in all_cols if c in df.columns]

    if not existing_data_cols:
        raise ValueError(
            f"宽表格式需要包含以下列之一: data0015..data2400, 实际列: {list(df.columns)}"
        )

    relevant_cols = set(_get_relevant_columns(data_point))
    use_cols = [c for c in existing_data_cols if c in relevant_cols]
    if not use_cols:
        raise ValueError(f"未找到 data_point={data_point} 对应的列")

    id_vars = ["index_code", "data_date"]
    if "source" in df.columns:
        id_vars.append("source")

    melted = df.melt(
        id_vars=id_vars,
        value_vars=use_cols,
        var_name="time_slot",
        value_name="value",
    )
    melted["value"] = pd.to_numeric(melted["value"], errors="coerce")

    if source_priority and "source" in melted.columns:
        melted["_source_rank"] = melted["source"].isna().astype(int)
        melted = melted.sort_values(
            ["index_code", "data_date", "time_slot", "_source_rank"],
            ascending=[True, True, True, False],
        )
        melted = melted.drop_duplicates(
            subset=["index_code", "data_date", "time_slot"],
            keep="first",
        )
        melted = melted.drop(columns=["_source_rank", "source"], errors="ignore")

    melted = melted.dropna(subset=["value"])
    melted = melted[["index_code", "data_date", "time_slot", "value"]].reset_index(drop=True)
    return melted


def load_long_csv(
    path: str,
    source_priority: bool = True,
) -> pd.DataFrame:
    """加载长表格式 CSV 文件。

    期望列: index_code | data_date | time_slot | value | [source]

    Parameters
    ----------
    path : str
        CSV 文件路径。
    source_priority : bool
        是否按 source 优先级去重。

    Returns
    -------
    pd.DataFrame
        标准长表格式。
    """
    df = pd.read_csv(path, encoding="utf-8")

    required = {"index_code", "data_date", "time_slot", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"长表格式缺少列: {missing}, 实际列: {list(df.columns)}")

    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    if source_priority and "source" in df.columns:
        df["_source_rank"] = df["source"].isna().astype(int)
        df = df.sort_values(
            ["index_code", "data_date", "time_slot", "_source_rank"],
            ascending=[True, True, True, False],
        )
        df = df.drop_duplicates(
            subset=["index_code", "data_date", "time_slot"],
            keep="first",
        )
        df = df.drop(columns=["_source_rank", "source"], errors="ignore")

    df = df.dropna(subset=["value"])
    df = df[["index_code", "data_date", "time_slot", "value"]].reset_index(drop=True)
    return df


def load_data(
    path: str,
    data_format: str = "auto",
    data_point: int = 96,
    source_priority: bool = True,
) -> pd.DataFrame:
    """加载本地数据，自动检测或指定格式。

    Parameters
    ----------
    path : str
        文件路径 (CSV/Excel)。
    data_format : str
        "auto" | "wide" | "long"。auto 根据列名自动检测。
    data_point : int
        仅 wide 格式需要 (24/48/96)。
    source_priority : bool
        是否按 source 优先级去重。

    Returns
    -------
    pd.DataFrame
        长表格式: index_code | data_date | time_slot | value
    """
    if path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
        tmp_path = path + ".tmp.csv"
        df.to_csv(tmp_path, index=False)
        result = load_data(tmp_path, data_format, data_point, source_priority)
        import os
        os.remove(tmp_path)
        return result

    if data_format == "auto":
        sample = pd.read_csv(path, nrows=3)
        all_cols = _get_all_columns()
        has_wide_cols = any(c in sample.columns for c in all_cols)
        has_long_cols = {"index_code", "data_date", "time_slot", "value"}.issubset(
            sample.columns
        )

        if has_wide_cols and not has_long_cols:
            data_format = "wide"
        elif has_long_cols:
            data_format = "long"
        else:
            raise ValueError(
                f"无法自动检测数据格式。请指定 data_format='wide' 或 'long'。"
            )

    if data_format == "wide":
        return load_wide_csv(path, data_point=data_point, source_priority=source_priority)
    elif data_format == "long":
        return load_long_csv(path, source_priority=source_priority)
    else:
        raise ValueError(f"未知 data_format: {data_format}")


def build_X_y(
    df: pd.DataFrame,
    target_code: str,
    feature_codes: List[str],
    dropna: bool = True,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """从长表格式构建 X, y 数据集 (melt→pivot→numpy)。

    Parameters
    ----------
    df : pd.DataFrame
        长表格式: index_code | data_date | time_slot | value
    target_code : str
        目标指标 index_code。
    feature_codes : list[str]
        特征指标 index_code 列表。
    dropna : bool
        是否删除含 NaN 的行。

    Returns
    -------
    X : np.ndarray
        特征矩阵 (n_samples × n_features)。
    y : np.ndarray
        目标向量 (n_samples,)。
    meta : pd.DataFrame
        元数据 (data_date, time_slot)。
    """
    all_codes = [target_code] + feature_codes
    available_codes = [c for c in all_codes if c in df["index_code"].unique()]

    if target_code not in available_codes:
        raise ValueError(f"目标指标 {target_code} 不在数据中")

    sub = df[df["index_code"].isin(available_codes)].copy()
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")

    pivoted = sub.pivot_table(
        index=["data_date", "time_slot"],
        columns="index_code",
        values="value",
    ).reset_index()

    feature_cols = [c for c in feature_codes if c in pivoted.columns]
    if not feature_cols:
        raise ValueError(f"特征指标均不在数据中: {feature_codes}")

    if dropna:
        cols_to_check = feature_cols + [target_code]
        pivoted = pivoted.dropna(subset=[c for c in cols_to_check if c in pivoted.columns])

    if pivoted.empty:
        raise ValueError("剔除 NaN 后无可用样本")

    X = pivoted[feature_cols].values.astype(np.float64)
    y = pivoted[target_code].values.astype(np.float64)
    meta = pivoted[["data_date", "time_slot"]].copy()

    return X, y, meta


def split_by_date(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    train_ratio: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """按日期顺序划分训练集/测试集 (时序安全，不随机)。

    Parameters
    ----------
    X : np.ndarray
    y : np.ndarray
    meta : pd.DataFrame
    train_ratio : float
        训练集比例 (0-1)。

    Returns
    -------
    X_train, X_test, y_train, y_test, meta_train, meta_test
    """
    dates = meta["data_date"].values
    unique_dates = sorted(set(str(d)[:10] for d in dates))
    n_train_dates = max(1, int(len(unique_dates) * train_ratio))

    train_date_set = set(unique_dates[:n_train_dates])
    train_mask = np.array([str(d)[:10] in train_date_set for d in dates])

    return (
        X[train_mask],
        X[~train_mask],
        y[train_mask],
        y[~train_mask],
        meta[train_mask].reset_index(drop=True),
        meta[~train_mask].reset_index(drop=True),
    )
