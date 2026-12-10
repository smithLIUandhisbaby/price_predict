# -*- coding: utf-8 -*-
"""Out-of-sample residual estimator for mid/long algorithm 4 intervals.

Algorithm 4's saved pkl is trained on the full ``time_slots`` window, so every
date inside that window is in-sample.  To obtain honest prediction errors we
replay the *already trained* model over the recent dates after the training
window and before day D, using the same predicted-boundary features that the
production D+2~D+7 path uses.  Nothing is fitted here — the pkl is used
read-only via ``model.predict``.

Residuals are then turned into a residual-quantile interval by delegating to
``long_short_fusion.residual_interval`` (the same pure function the -1 fusion
and emergency paths use), giving confidence_type=1/2/3 rows with a consistent
contract.

Known limitation: ``predict_daily_long_detail`` is overwritten per
(model_id, data_date), so only the latest boundary version (typically the D+2
one) is retained.  Residuals therefore mostly reflect D+2-scale errors;
D+5~D+7 intervals will be narrower than reality.  Horizon-specific intervals
would require keeping multiple boundary versions (schema change, out of scope).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.common.logging import get_logger
from src.db.data_rules import get_relevant_data_columns
from src.db.operations import query_to_dataframe
from src.db.schema import TABLE_ORIGINAL, TABLE_PREDICT_DAILY_LONG_DETAIL
from src.modeling.ensemble.long_short_fusion import residual_interval
from src.modeling.trainer import build_X_from_raw
from src.serving.common import validate_predict_data

logger = get_logger("predict_long")


def resolve_replay_dates(
    conn,
    target_code: str,
    time_slots: List[Dict[str, str]],
    predict_date: str,
    replay_days: int,
    allow_in_sample_fallback: bool = False,
) -> List[str]:
    """Return recent out-of-sample dates strictly between training end and D.

    The saved pkl was refit on the full training window, so anything inside
    ``time_slots`` is in-sample and would yield optimistically narrow intervals.
    We therefore start at ``max(endDate) + 1`` and stop before ``predict_date``.

    Args:
        conn: DB connection.
        target_code: target price index_code (read from the model config).
        time_slots: list of ``{"startDate": ..., "endDate": ...}`` segments.
        predict_date: day D (``YYYY-MM-DD``); replay dates are strictly before it.
        replay_days: maximum number of recent dates to replay.
        allow_in_sample_fallback: if True and no out-of-sample dates exist, fall
            back to the tail of the training window (WARNING; intervals too narrow).

    Returns:
        Sorted ascending list of ``YYYY-MM-DD`` strings (may be empty).
    """
    if replay_days <= 0:
        return []

    d0 = datetime.strptime(predict_date, "%Y-%m-%d")
    ends = [
        datetime.strptime(s["endDate"], "%Y-%m-%d")
        for s in time_slots
        if s.get("endDate")
    ]

    if not ends:
        if not allow_in_sample_fallback:
            logger.warning("训练窗口为空，且未启用样本内回退，跳过残差回放")
            return []
        lower = d0 - timedelta(days=max(replay_days, 1))
        logger.warning("训练窗口为空，回退到 D 前 %d 天做残差回放（样本内）", replay_days)
    else:
        train_end = max(ends)
        lower = train_end + timedelta(days=1)
        if lower >= d0:
            if not allow_in_sample_fallback:
                logger.warning(
                    "训练窗口结束日 %s 已不早于 D=%s，且未启用样本内回退，跳过残差回放",
                    train_end.date(), predict_date,
                )
                return []
            starts = [
                datetime.strptime(s["startDate"], "%Y-%m-%d")
                for s in time_slots
                if s.get("startDate")
            ]
            window_start = max(starts) if starts else train_end - timedelta(days=replay_days)
            lower = max(window_start, train_end - timedelta(days=max(replay_days, 1)))
            logger.warning(
                "样本外日期不足，回退到训练窗口尾部 [%s, %s] 做残差回放（样本内，区间偏窄）",
                lower.date(), train_end.date(),
            )

    upper = d0 - timedelta(days=1)
    if lower > upper:
        return []

    sql = f"""
        SELECT DISTINCT data_date
        FROM {TABLE_ORIGINAL}
        WHERE index_code = '{target_code}'
          AND data_date >= '{lower.strftime("%Y-%m-%d")}'
          AND data_date <= '{upper.strftime("%Y-%m-%d")}'
          AND (source IS NULL OR source = 1)
        ORDER BY data_date DESC
        LIMIT {replay_days}
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        return []
    dates = [
        d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
        for d in df["data_date"].tolist()
    ]
    return sorted(dates)


def load_replay_frames(
    conn,
    model_id: int,
    target_code: str,
    dates: List[str],
    data_point: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Batch-load predicted boundaries and actual target curves for replay dates.

    Boundaries come from ``predict_daily_long_detail`` (same source as the
    production path); actuals come from ``original_data``.  Two queries total
    instead of 2N, keeping the replay cheap.
    """
    if not dates:
        return pd.DataFrame(), pd.DataFrame()

    data_cols = get_relevant_data_columns(data_point)
    cols_str = ", ".join(data_cols)
    dates_sql = ", ".join(f"'{d}'" for d in dates)

    boundary_sql = f"""
        SELECT index_code, data_date, {cols_str}
        FROM {TABLE_PREDICT_DAILY_LONG_DETAIL}
        WHERE model_id = {model_id}
          AND data_date IN ({dates_sql})
    """
    actual_sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               index_code, data_date, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code = '{target_code}'
          AND data_date IN ({dates_sql})
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date, source NULLS FIRST
    """
    return query_to_dataframe(conn, boundary_sql), query_to_dataframe(conn, actual_sql)


def estimate_residuals(
    conn,
    model,
    model_id: int,
    target_code: str,
    feature_codes: List[str],
    time_slots: List[Dict[str, str]],
    data_point: int,
    predict_date: str,
    settings: Dict[str, Any],
) -> np.ndarray:
    """Collect ``y_true - y_hat`` over out-of-sample replay dates.

    Uses only ``model.predict`` — the pkl is never refit or modified.  Each
    replay date's X is built solely from the predicted boundary rows, matching
    the production D+2~D+7 feature distribution; using actual boundaries here
    would understate uncertainty.
    """
    replay_days = int(settings.get("replay_days", 30))
    fallback = bool(settings.get("allow_in_sample_fallback", False))
    dates = resolve_replay_dates(
        conn, target_code, time_slots, predict_date, replay_days,
        allow_in_sample_fallback=fallback,
    )
    if not dates:
        logger.warning("算法4残差回放：无可用回放日期，区间退化为零宽")
        return np.array([], dtype=np.float64)

    boundaries, actuals = load_replay_frames(
        conn, model_id, target_code, dates, data_point,
    )
    data_cols = get_relevant_data_columns(data_point)
    chunks: List[np.ndarray] = []
    valid_days = 0

    for day in dates:
        b_day = boundaries[boundaries["data_date"].astype(str) == day]
        if b_day.empty:
            logger.warning("算法4残差回放：%s 无预测边界，跳过", day)
            continue

        a_day = actuals[actuals["data_date"].astype(str) == day]
        if a_day.empty:
            logger.warning("算法4残差回放：%s 无实际电价，跳过", day)
            continue

        try:
            X_hist = build_X_from_raw(b_day, feature_codes)
            validate_predict_data(X_hist, hint="算法4残差回放特征校验失败")
            y_hat = np.asarray(model.predict(X_hist), dtype=np.float64).reshape(-1)
            y_true = np.asarray(a_day[data_cols].iloc[0], dtype=np.float64).reshape(-1)
        except Exception:
            logger.warning("算法4残差回放：%s 回放失败，跳过", day, exc_info=True)
            continue

        if len(y_hat) != len(y_true):
            logger.warning(
                "算法4残差回放：%s 预测点数 %d != 真实点数 %d，跳过",
                day, len(y_hat), len(y_true),
            )
            continue
        mask = ~(np.isnan(y_true) | np.isnan(y_hat))
        if mask.any():
            chunks.append((y_true - y_hat)[mask])
            valid_days += 1

    min_days = int(settings.get("min_replay_days", 7))
    if valid_days < min_days:
        logger.warning(
            "算法4残差回放：有效回放天数 %d < 下限 %d，区间退化为零宽",
            valid_days, min_days,
        )
        return np.array([], dtype=np.float64)

    residuals = np.concatenate(chunks)
    logger.info(
        "算法4残差回放完成：%d 天，%d 个有效残差",
        len(dates), len(residuals),
    )
    return residuals


def build_interval(
    y_pred: np.ndarray,
    residuals: np.ndarray,
    q_low: float,
    q_high: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lower, upper) via the shared residual-quantile helper.

    ``residual_interval`` already guarantees lower <= point <= upper and
    degrades to a zero-width interval when no valid residuals are available.
    """
    return residual_interval(y_pred, residuals, q_low, q_high)
