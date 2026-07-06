# -*- coding: utf-8 -*-
"""
Pearson 相关系数分析的特征矩阵构建模块。

参考 V3 CorrelationAnalysis.py 的 data_process() 方法：
  - 每行 = 一个时间点（一天 × 一个时刻）
  - 每列 = 一个特征（原始指标值 / 时间序列特征）
  - dropna 后计算 DataFrame.corr(method='pearson')
"""

from typing import Dict, List
from datetime import date

import pandas as pd
import numpy as np

from src.common.logging import get_logger
from src.db.data_rules import get_relevant_data_columns

logger = get_logger("correlation_features")


def _melt_index_to_timeseries(
    df: pd.DataFrame,
    src_index_id: int,
    data_point: int,
) -> pd.Series:
    """将单个指标的宽表 (n_days × n_cols) 展开为长 Series。

    返回以 (data_date, slot_index) 为 index 的 Series，slot_index ∈ [0, data_point)。
    """
    relevant = get_relevant_data_columns(data_point)
    data_cols = [c for c in relevant if c in df.columns]
    if not data_cols:
        return pd.Series(dtype=float)

    long = df.melt(
        id_vars=["data_date"],
        value_vars=data_cols,
        var_name="col_name",
        value_name="value",
    )
    col_to_slot = {c: i for i, c in enumerate(data_cols)}
    long["slot_index"] = long["col_name"].map(col_to_slot)
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long.set_index(["data_date", "slot_index"]).sort_index()
    long.index = long.index.set_levels(
        [long.index.levels[0].astype(str), long.index.levels[1]]
    )
    return long["value"].rename(src_index_id)


def _build_time_features(
    datalist: List[date],
    data_point: int,
) -> pd.DataFrame:
    """构建时间特征：时刻序号 quarter、星期 week、节假日 holiday。"""
    rows = []
    for d in datalist:
        weekday = d.weekday() + 1
        is_holiday = 1 if d.weekday() >= 5 else 0
        date_str = d.isoformat()
        for slot in range(data_point):
            rows.append({
                "data_date": date_str,
                "slot_index": slot,
                "quarter": slot + 1,
                "week": weekday,
                "holiday": is_holiday,
            })
    df = pd.DataFrame(rows)
    return df.set_index(["data_date", "slot_index"])


def build_feature_matrix(
    index_dfs: Dict[int, pd.DataFrame],
    datalist: List[date],
    data_point: int,
) -> pd.DataFrame:
    """构建用于 Pearson 计算的特征矩阵。

    返回 DataFrame, index=(data_date, slot_index), columns=各特征名。
    """
    raw_series: Dict[int, pd.Series] = {}
    for sid, df in index_dfs.items():
        s = _melt_index_to_timeseries(df, sid, data_point)
        if not s.empty:
            raw_series[sid] = s

    if not raw_series:
        return pd.DataFrame()

    time_df = _build_time_features(datalist, data_point)
    full_index = time_df.index
    logger.info("时间特征: %d 列, %d 行", time_df.shape[1], len(full_index))

    base = pd.DataFrame({sid: s.reindex(full_index) for sid, s in raw_series.items()})
    logger.info("原始值矩阵: %dx%d", base.shape[0], base.shape[1])

    matrix = pd.concat([base, time_df], axis=1)
    before = len(matrix)
    matrix = matrix.dropna(axis=0, how="any").reset_index(drop=True)
    after = len(matrix)
    if before > after:
        logger.info("dropna: %d → %d 行", before, after)

    return matrix
