# -*- coding: utf-8 -*-
"""Shared helpers for prediction modules.

Functions here are used by both the short-term predictor
(``predictor.py``) and the long-term predictor
(``long_predictor.py``).  DRYsing these avoids a class of copy-paste
bugs where one module is updated but the other isn't.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.logging import get_logger
from src.db.connection import get_connection
from src.db.operations import query_to_dataframe
from src.db.schema import (
    TABLE_MODEL,
    TABLE_SRC_INDEX,
    TABLE_TRAINING_ARITHMETIC_BASE,
)

logger = get_logger("serving_common")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_id: int, algorithm: int, model_dir: str):
    """Load a persisted model through the shared algorithm factory."""
    from src.modeling.models import create_model

    path = os.path.join(model_dir, f"{model_id}_{algorithm}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"模型文件不存在: {path}")

    model = create_model(algorithm)
    model.load(path)
    logger.info("模型加载成功: %s (algorithm=%d)", path, algorithm)
    return model


# ---------------------------------------------------------------------------
# Config readers
# ---------------------------------------------------------------------------

def load_base_params(conn, model_id: int) -> Dict[str, str]:
    """Read base params including ``point`` from training arithmetic base."""
    sql = f"""
        SELECT para_name, para_value
        FROM {TABLE_TRAINING_ARITHMETIC_BASE}
        WHERE model_id = {model_id}
    """
    df = query_to_dataframe(conn, sql)
    params: Dict[str, str] = {}
    for _, row in df.iterrows():
        params[row["para_name"]] = row["para_value"]
    return params


def load_model_config(conn, model_id: int) -> Dict[str, Any]:
    """Read target_index_code + time_slots + type from biz_price_model.

    ``type`` is used by the correction layer:
      * ``'day'``     — real-time price prediction; supports auto (2) and manual (3) boundary correction
      * ``'dayPrev'`` — day-ahead price prediction; supports manual (3) correction only
    """
    sql = f"""
        SELECT id, target_index_code, time_slots, type
        FROM {TABLE_MODEL}
        WHERE id = {model_id}
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        raise ValueError(f"模型 {model_id} 不存在")

    row = df.iloc[0]
    from src.common.kit import parse_time_slots
    return {
        "target_code": row["target_index_code"],
        "time_slots": parse_time_slots(row["time_slots"]),
        "type": "" if row["type"] is None else str(row["type"]),
    }


def load_feature_list(
    conn, model_id: int, exclude_code: Optional[str] = None,
) -> List[str]:
    """Read feature index_codes with actual_selected=true.

    When *exclude_code* is provided (typically the model's
    ``target_index_code``), any feature matching it is silently removed
    from the returned list.  This prevents the target variable from
    leaking into the feature matrix.
    """
    sql = f"""
        SELECT index_code
        FROM {TABLE_SRC_INDEX}
        WHERE model_id = {model_id}
          AND actual_selected = true
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        raise ValueError(f"模型 {model_id}: 无 actual_selected=true 的特征")
    codes = df["index_code"].tolist()
    if exclude_code and exclude_code in codes:
        codes.remove(exclude_code)
        logger.info(
            "目标指标 %s 已从特征列表中排除（防止数据泄漏）", exclude_code,
        )
    return codes


# ---------------------------------------------------------------------------
# data_point probe
# ---------------------------------------------------------------------------

def probe_predict_row_data_point(
    conn,
    index_codes: List[str],
    predict_date: str,
) -> "object | None":
    """Fetch ``data_point`` from one row matching *predict_date*.

    Used by :func:`resolve_data_point` layer L2 when
    ``base_params['point']`` is missing or invalid.
    """
    from src.db.schema import TABLE_ORIGINAL

    codes_in = ", ".join(f"'{c}'" for c in index_codes)
    sql = f"""
        SELECT data_point
        FROM {TABLE_ORIGINAL}
        WHERE index_code IN ({codes_in})
          AND data_date = '{predict_date}'
        LIMIT 1
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        return None
    return df.iloc[0]["data_point"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_predict_data(X: np.ndarray, hint: str = "") -> None:
    """Validate prediction data integrity — no NaN allowed.

    Parameters
    ----------
    X : ndarray
        Feature matrix to validate.
    hint : str
        Additional hint appended to the NaN error message (e.g.
        ``"请先执行 clean_data.py"``).
    """
    if len(X) == 0:
        raise ValueError("预测数据为空")

    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        total = X.size
        msg = f"预测数据包含 {nan_count}/{total} 个 NaN"
        if hint:
            msg += f"，{hint}"
        raise ValueError(msg)
