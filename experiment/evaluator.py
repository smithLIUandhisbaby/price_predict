# -*- coding: utf-8 -*-
"""
Evaluator — 指标计算与结果输出。

提供电价预测专用评估指标和结果导出功能。
所有指标计算基于 numpy 数组，与 src/common/metrics.py 保持一致。
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def smape(y_pred, y_true):
    """对称 MAPE (Symmetric Mean Absolute Percentage Error)。"""
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    abs_diff = np.abs(y_pred - y_true)
    denominator = np.abs(y_pred) + np.abs(y_true)
    mask = denominator > 0.0
    ratios = np.zeros_like(abs_diff)
    ratios[mask] = abs_diff[mask] / denominator[mask]
    return float(np.mean(ratios) * 200.0)


def wmape(y_pred, y_true):
    """加权 MAPE (Weighted MAPE)。"""
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    abs_diff_sum = np.sum(np.abs(y_pred - y_true))
    true_abs_sum = np.sum(np.abs(y_true))
    if true_abs_sum == 0.0:
        return 0.0

    return float(min(abs_diff_sum / true_abs_sum, 1.0))


def mape(y_pred, y_true):
    """标准 MAPE (Mean Absolute Percentage Error)。"""
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    mask = y_true != 0.0
    if not np.any(mask):
        return 0.0

    ape = np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])
    return float(np.mean(ape))


def rmse(y_pred, y_true):
    """均方根误差 (Root Mean Square Error)。"""
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_pred, y_true):
    """平均绝对误差 (Mean Absolute Error)。"""
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    return float(np.mean(np.abs(y_pred - y_true)))


def compute_all_metrics(y_pred, y_true) -> Dict[str, float]:
    """计算全部评估指标。

    Returns
    -------
    dict
        {
            "mape": float,       # 平均绝对百分比误差
            "smape": float,      # 对称 MAPE
            "wmape": float,      # 加权 MAPE
            "rmse": float,       # 均方根误差
            "mae": float,        # 平均绝对误差
            "accuracy": float,   # 准确率 (1 - mape)
        }
    """
    mape_val = mape(y_pred, y_true)
    return {
        "mape": mape_val,
        "smape": smape(y_pred, y_true),
        "wmape": wmape(y_pred, y_true),
        "rmse": rmse(y_pred, y_true),
        "mae": mae(y_pred, y_true),
        "accuracy": 1.0 - mape_val,
    }


def compute_segment_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    n_slots_per_day: int = 96,
    segment_size: int = 1,
) -> pd.DataFrame:
    """按时间段分段计算指标。

    Parameters
    ----------
    y_pred, y_true : np.ndarray
    n_slots_per_day : int
        每天的时间点数。
    segment_size : int
        每段包含的时间点数。

    Returns
    -------
    pd.DataFrame
        各段指标汇总。
    """
    n_total = len(y_pred)
    n_days = n_total // n_slots_per_day
    if n_days == 0:
        return pd.DataFrame()

    results = []
    for seg_start in range(0, n_slots_per_day, segment_size):
        seg_end = min(seg_start + segment_size, n_slots_per_day)
        seg_name = f"{seg_start:02d}-{seg_end:02d}"

        seg_preds = []
        seg_trues = []
        for day in range(n_days):
            start = day * n_slots_per_day + seg_start
            end = day * n_slots_per_day + seg_end
            seg_preds.extend(y_pred[start:end])
            seg_trues.extend(y_true[start:end])

        seg_preds = np.array(seg_preds)
        seg_trues = np.array(seg_trues)

        metrics = compute_all_metrics(seg_preds, seg_trues)
        metrics["segment"] = seg_name
        results.append(metrics)

    return pd.DataFrame(results)


def output_results(
    results: List[Dict[str, Any]],
    output_path: str,
    model_name: str = "model",
) -> str:
    """将实验结果导出为 CSV。

    Parameters
    ----------
    results : list[dict]
        实验结果列表。
    output_path : str
        输出目录。
    model_name : str
        模型名称 (用于文件命名)。

    Returns
    -------
    str
        输出文件路径。
    """
    os.makedirs(output_path, exist_ok=True)
    filepath = os.path.join(output_path, f"{model_name}_results.csv")

    df = pd.DataFrame(results)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    return filepath


def output_comparison(
    comparisons: Dict[str, Dict[str, float]],
    output_path: str,
) -> str:
    """输出多模型对比结果。

    Parameters
    ----------
    comparisons : dict
        {model_name: {metric_name: value, ...}}
    output_path : str
        输出目录。

    Returns
    -------
    str
        输出文件路径。
    """
    os.makedirs(output_path, exist_ok=True)
    filepath = os.path.join(output_path, "model_comparison.csv")

    rows = []
    for model_name, metrics in comparisons.items():
        row = {"model": model_name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    return filepath
