# -*- coding: utf-8 -*-
"""
Long-term electricity price predictor.

Reads predicted boundary conditions from
``biz_price_model_predict_daily_long_detail`` and uses them as input
features to predict electricity prices for D+2~D+7.

Flow (for each D+k):
  1. Load raw data from ``biz_price_model_original_data`` for D+k
     (may be empty for future dates — that's expected)
  2. Load predicted boundary conditions from ``predict_daily_long_detail``
     for D+k
  3. Override raw data with predicted boundary conditions
  4. Build X matrix → model.predict → write to ``predict_long_detail``
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.common.config import get_config
from src.common.logging import get_logger
from src.db.connection import get_connection
from src.db.data_rules import (
    get_predict_detail_columns,
    get_detail_column_mapping,
    get_relevant_data_columns,
    resolve_data_point,
)
from src.db.operations import delete_and_insert, query_to_dataframe
from src.db.schema import (
    TABLE_ORIGINAL,
    TABLE_PREDICT_DAILY_LONG_DETAIL,
    TABLE_PREDICT_LONG_DETAIL,
)
from src.modeling.long_term.interval_estimator import (
    build_interval,
    estimate_residuals,
)
from src.modeling.trainer import build_X_from_raw, _probe_target_row_data_point
from src.serving.common import (
    load_model,
    load_base_params,
    load_model_config,
    load_feature_list,
    validate_predict_data,
)

logger = get_logger("predict_long")

_FORWARD_DAYS = list(range(2, 8))


# ---------------------------------------------------------------------------
# Data loading for a single date (long-predictor specific)
# ---------------------------------------------------------------------------


def _load_raw_data(
    conn, index_codes: List[str], target_date: str, data_point: int = 96,
) -> pd.DataFrame:
    """Load data from original_data for a specific date (may be empty)."""
    data_cols = get_relevant_data_columns(data_point)
    cols_str = ", ".join(data_cols)
    codes_in = ", ".join(f"'{c}'" for c in index_codes)
    sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               index_code, data_date, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code IN ({codes_in})
          AND data_date = '{target_date}'
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date, source NULLS FIRST
    """
    return query_to_dataframe(conn, sql)


def _load_boundary_overrides(
    conn, model_id: int, target_date: str, data_point: int = 96,
) -> pd.DataFrame:
    """Load predicted boundary conditions from predict_daily_long_detail."""
    data_cols = get_relevant_data_columns(data_point)
    cols_str = ", ".join(data_cols)
    sql = f"""
        SELECT index_code, data_date, {cols_str}
        FROM {TABLE_PREDICT_DAILY_LONG_DETAIL}
        WHERE model_id = {model_id}
          AND data_date = '{target_date}'
    """
    return query_to_dataframe(conn, sql)


def _apply_boundary_overrides(
    raw_df: pd.DataFrame, overrides: pd.DataFrame,
) -> pd.DataFrame:
    """Replace rows in raw_df whose index_code appears in overrides."""
    if overrides.empty:
        return raw_df
    override_codes = set(overrides["index_code"].astype(str).tolist())
    if not override_codes:
        return raw_df
    kept = raw_df[~raw_df["index_code"].astype(str).isin(override_codes)]
    common_cols = [c for c in raw_df.columns if c in overrides.columns]
    overrides = overrides[common_cols]
    return pd.concat([kept, overrides], ignore_index=True)


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _build_long_row(
    model_id: int,
    algorithm: int,
    target_date: str,
    y_pred: np.ndarray,
    data_point: int,
    confidence_type: int,
) -> Dict[str, Any]:
    """Build one wide-format predict_long_detail row."""
    detail_cols = get_predict_detail_columns()
    mapping = get_detail_column_mapping(data_point)
    n_points = min(len(y_pred), len(mapping))

    row: Dict[str, Any] = {
        "model_id": model_id,
        "algorithm": algorithm,
        "data_date": target_date,
        "predict_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "confidence_type": confidence_type,
    }
    for i in range(n_points):
        row[detail_cols[mapping[i]]] = float(y_pred[i])
    return row


def _write_long_result(
    conn, model_id: int, algorithm: int, target_date: str,
    y_pred: np.ndarray, data_point: int = 96,
) -> None:
    """Write point prediction result to predict_long_detail (idempotent)."""
    row = _build_long_row(
        model_id, algorithm, target_date, y_pred,
        data_point=data_point, confidence_type=1,
    )
    df = pd.DataFrame([row])
    where = (
        f"model_id = {model_id} AND algorithm = {algorithm} "
        f"AND data_date = '{target_date}'"
    )
    delete_and_insert(conn, df, TABLE_PREDICT_LONG_DETAIL, where)
    logger.info("中长期预测结果已写入: %s (confidence_type=1)", target_date)


def _write_long_interval_result(
    conn,
    model_id: int,
    algorithm: int,
    target_date: str,
    y_pred: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    data_point: int = 96,
) -> None:
    """Write point/upper/lower rows to predict_long_detail.

    Long-term prediction has no correction/data_type dimension, so the
    idempotency scope remains ``model_id + algorithm + data_date`` and
    intentionally omits confidence_type to replace the full trio together.
    """
    rows = [
        _build_long_row(
            model_id, algorithm, target_date, y_pred,
            data_point=data_point, confidence_type=1,
        ),
        _build_long_row(
            model_id, algorithm, target_date, y_upper,
            data_point=data_point, confidence_type=2,
        ),
        _build_long_row(
            model_id, algorithm, target_date, y_lower,
            data_point=data_point, confidence_type=3,
        ),
    ]
    df = pd.DataFrame(rows)
    where = (
        f"model_id = {model_id} AND algorithm = {algorithm} "
        f"AND data_date = '{target_date}'"
    )
    delete_and_insert(conn, df, TABLE_PREDICT_LONG_DETAIL, where)
    logger.info("中长期预测结果已写入: %s (confidence_type=1/2/3)", target_date)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_long_predict(
    model_id: int,
    algorithm: int,
    predict_date: str,
    dry_run: bool = False,
) -> Dict[str, str]:
    """Predict electricity prices for D+2~D+7.

    Parameters
    ----------
    model_id : int
        Model ID from ``biz_price_model``.
    algorithm : int
        Algorithm type code (1 = Lasso, 2 = Ridge, ...).
    predict_date : str
        Day D in ``YYYY-MM-DD`` format.  D+2 through D+7 will be predicted.
    dry_run : bool
        If True, compute everything but skip DB writes.

    Returns
    -------
    dict
        ``{"status": "success|failed", "errorMsg": "..."}``
    """
    if algorithm in (7, -1):
        return {
            "status": "failed",
            "errorMsg": (
                f"algorithm={algorithm} 是 D+1 专属的运行时算法，"
                "中长期预测(D+2~D+7)不支持；请使用 4 (LightGBM, 默认) "
                "或其他离线训练的算法"
            ),
        }

    config = get_config()
    db_params = config.get_db_connection_params()
    result: Dict[str, str] = {"status": "success", "errorMsg": ""}

    try:
        # Step 1: Load model
        model_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "model",
        )
        model = load_model(model_id, algorithm, model_dir)

        with get_connection(db_params) as conn:
            # Step 1a: Base params
            base_params = load_base_params(conn, model_id)

            # Step 2: Model config
            model_config = load_model_config(conn, model_id)
            target_code = model_config["target_code"]

            # Step 3: Feature list
            feature_codes = load_feature_list(conn, model_id, exclude_code=target_code)
            all_codes = [target_code] + feature_codes

            # Resolve data_point — probe the target index's cadence from
            # original_data within the model's training time_slots.
            # This matches the trainer's approach and avoids the pitfall
            # of probing future dates (D+2~D+7) that may have no data,
            # which would incorrectly fall back to default 96.
            time_slots = model_config["time_slots"]
            target_row_dp = _probe_target_row_data_point(
                conn, target_code, time_slots,
            )
            data_point = resolve_data_point(
                base_params, row_data_point=target_row_dp,
            )

            # Step 3.5: algorithm-4 residual interval setup.
            # Only algorithm 4 (plain LightGBM) enters this path.  We never add
            # predict_interval to the model class — doing so would also make
            # D+1's predict.py write intervals (it uses the same hasattr check).
            # Models that already expose predict_interval keep top priority.
            use_residual = (
                algorithm == 4 and not hasattr(model, "predict_interval")
            )
            interval_settings: Dict[str, Any] = {}
            if use_residual:
                interval_settings = config.get_mid_long_interval_settings()
                use_residual = bool(interval_settings.get("enabled", True))

            residuals = np.array([], dtype=np.float64)
            if use_residual and not dry_run:
                try:
                    residuals = estimate_residuals(
                        conn, model, model_id, target_code, feature_codes,
                        time_slots, data_point, predict_date, interval_settings,
                    )
                    if len(residuals) == 0:
                        logger.warning("算法4样本外残差为空，置信区间退化为零宽")
                except Exception:
                    logger.warning(
                        "算法4残差回放失败，置信区间退化为零宽", exc_info=True)
                    residuals = np.array([], dtype=np.float64)

            # Step 4: For each D+k, predict
            d0 = datetime.strptime(predict_date, "%Y-%m-%d")
            forward_dates = [
                (d0 + timedelta(days=k)).strftime("%Y-%m-%d")
                for k in _FORWARD_DAYS
            ]
            predicted = 0
            for target_date in forward_dates:
                logger.info("预测日期: %s", target_date)

                # Load raw data (may be empty for future dates)
                raw_df = _load_raw_data(conn, all_codes, target_date, data_point)

                # Load predicted boundary conditions
                boundary_df = _load_boundary_overrides(
                    conn, model_id, target_date, data_point,
                )
                if boundary_df.empty:
                    logger.warning(
                        "D+%s (%s) 无预测边界条件 — 跳过",
                        target_date, target_date,
                    )
                    continue

                # If no raw data for this date, create a skeleton from boundary
                if raw_df.empty:
                    raw_df = boundary_df.copy()
                else:
                    raw_df = _apply_boundary_overrides(raw_df, boundary_df)

                # Build X
                X = build_X_from_raw(raw_df, feature_codes)

                # Validate
                validate_predict_data(X, hint="请先执行 predict_boundary.py 生成边界条件")

                if dry_run:
                    logger.info(
                        "[DRY-RUN] X=%s, 将预测 %s 的 %d 个时刻点",
                        X.shape, target_date, X.shape[0],
                    )
                    predicted += 1
                    continue

                # Predict
                if hasattr(model, "predict_interval"):
                    y_pred, y_lower, y_upper = model.predict_interval(X)
                    logger.info(
                        "预测完成: %s, %d 个时刻点 (confidence_type=1/2/3)",
                        target_date, len(y_pred),
                    )
                    _write_long_interval_result(
                        conn, model_id, algorithm, target_date,
                        y_pred, y_lower, y_upper,
                        data_point=data_point,
                    )
                elif use_residual:
                    # Algorithm 4: residual-quantile interval from the
                    # out-of-sample replay errors computed once above.
                    y_pred = model.predict(X)
                    q_low, q_high = interval_settings["interval_quantiles"]
                    y_lower, y_upper = build_interval(
                        y_pred, residuals, q_low, q_high,
                    )
                    logger.info(
                        "预测完成: %s, %d 个时刻点 (残差分位区间 confidence_type=1/2/3)",
                        target_date, len(y_pred),
                    )
                    _write_long_interval_result(
                        conn, model_id, algorithm, target_date,
                        y_pred, y_lower, y_upper,
                        data_point=data_point,
                    )
                else:
                    y_pred = model.predict(X)
                    logger.info(
                        "预测完成: %s, %d 个时刻点 (confidence_type=1)",
                        target_date, len(y_pred),
                    )
                    _write_long_result(
                        conn, model_id, algorithm, target_date, y_pred,
                        data_point=data_point,
                    )
                predicted += 1

            logger.info("中长期预测完成：预测 %d 天", predicted)
            if predicted == 0:
                raise ValueError("所有 D+2~D+7 日期均无预测边界条件")

    except Exception as e:
        logger.exception("中长期预测失败 model_id=%s", model_id)
        result = {"status": "failed", "errorMsg": str(e)}

    return result
