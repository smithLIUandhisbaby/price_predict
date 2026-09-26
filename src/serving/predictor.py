# -*- coding: utf-8 -*-
"""
Prediction orchestrator for electricity price prediction.

Flow:
  1. Load model from model/{model_id}_{algorithm}.pkl
  2. Read model config (target_index_code, time_slots)
  3. Read feature list from biz_price_model_src_index
  4. Load data from biz_arithmetic_relevance_original_data
  5. Build X matrix (same melt→pivot→numpy as training)
  6. Validate data integrity (no NaN allowed)
  7. model.predict(X) → 96 time-point predictions
  8. Write results to biz_price_model_predict_detail

Returns: {"status":"success|failed","errorMsg":"..."}
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.config import get_config
from src.common.logging import get_logger
from src.db.connection import get_connection
from src.db.data_rules import (
    get_predict_detail_columns,
    get_relevant_data_columns,
    get_detail_column_mapping,
    resolve_data_point,
)
from src.db.operations import delete_and_insert, query_to_dataframe
from src.db.schema import (
    TABLE_ORIGINAL,
    TABLE_PREDICT_DETAIL,
    TABLE_PREDICT_DAILY_DETAIL,
)
from src.modeling.trainer import build_X_from_raw
from src.serving.common import (
    load_model,
    load_base_params,
    load_model_config,
    load_feature_list,
    probe_predict_row_data_point,
    validate_predict_data,
)

logger = get_logger("predictor")


# Valid values for predict.py --correction-type and predict_detail.data_type:
#   1 = original (raw boundary conditions)
#   2 = auto-corrected (stat_mean3 / future ML)
#   3 = manually-corrected
_VALID_CORRECTION_TYPES = {1, 2, 3}


# ---------------------------------------------------------------------------
# Data loading (predictor-specific)
# ---------------------------------------------------------------------------


def _load_predict_data(
    conn,
    index_codes: List[str],
    predict_date: str,
    data_point: int = 96,
) -> pd.DataFrame:
    """Load data from the source table for prediction date.

    Only the relevant columns for the given *data_point* are selected.
    Source-priority rule (same as training): prefer ``source IS NULL``
    over ``source = 1`` for each ``(index_code, data_date)`` pair.
    """
    data_cols = get_relevant_data_columns(data_point)
    cols_str = ", ".join(data_cols)
    codes_in = ", ".join(f"'{c}'" for c in index_codes)

    sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               index_code, data_date, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code IN ({codes_in})
          AND data_date = '{predict_date}'
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date, source NULLS FIRST
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        raise ValueError(
            f"预测日 {predict_date} 无可用数据 (source IS NULL / source=1)，"
            f"请先执行 clean_data.py 写入 source=1 清洗值"
        )
    return df


def _load_correction_overrides(
    conn,
    model_id: int,
    predict_date: str,
    correction_type: int,
    data_point: int = 96,
) -> pd.DataFrame:
    """Load corrected boundary rows from biz_price_model_predict_daily_detail.

    Returns rows matching ``(model_id, data_date, correction_type)`` —
    one row per ``index_code`` that has been corrected.  Empty result is
    fine: the caller will simply not override anything.

    The returned DataFrame uses the same columns as
    :func:`_load_predict_data` (``index_code, data_date, <data cols>``)
    so it can be concatenated and DISTINCT-deduplicated against the
    raw frame.
    """
    if correction_type not in (2, 3):
        return pd.DataFrame()
    data_cols = get_relevant_data_columns(data_point)
    cols_str = ", ".join(data_cols)
    sql = f"""
        SELECT index_code, data_date, {cols_str}
        FROM {TABLE_PREDICT_DAILY_DETAIL}
        WHERE model_id = {model_id}
          AND data_date = '{predict_date}'
          AND correction_type = {correction_type}
    """
    return query_to_dataframe(conn, sql)


def _apply_correction_overrides(
    raw_df: pd.DataFrame,
    overrides: pd.DataFrame,
) -> pd.DataFrame:
    """Replace rows in *raw_df* whose ``index_code`` appears in *overrides*.

    For each ``index_code`` present in *overrides*, the corresponding
    row in *raw_df* (matching index_code + data_date) is dropped and the
    override row inserted in its place.  Indices not present in
    *overrides* pass through unchanged — this implements the "only the
    five mapped boundary indices are replaced; other features keep
    their original values" rule from docs/修正模块开发文档.md §9.
    """
    if overrides.empty:
        return raw_df

    override_codes = set(overrides["index_code"].astype(str).tolist())
    if not override_codes:
        return raw_df

    kept = raw_df[~raw_df["index_code"].astype(str).isin(override_codes)]
    # Align column set — overrides table may be a subset of data cols
    common_cols = [c for c in raw_df.columns if c in overrides.columns]
    overrides = overrides[common_cols]
    merged = pd.concat([kept, overrides], ignore_index=True)
    return merged


# ---------------------------------------------------------------------------
# Result writing
# ---------------------------------------------------------------------------

def _build_predict_row(
    model_id: int,
    algorithm: int,
    predict_date: str,
    y_pred: np.ndarray,
    data_point: int,
    data_type: int,
    confidence_type: int,
) -> Dict[str, Any]:
    """Build one wide-format predict_detail row."""
    detail_cols = get_predict_detail_columns()
    mapping = get_detail_column_mapping(data_point)
    n_points = min(len(y_pred), len(mapping))

    row: Dict[str, Any] = {
        "model_id": model_id,
        "algorithm": algorithm,
        "data_date": predict_date,
        "predict_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "data_type": data_type,
        "confidence_type": confidence_type,
    }
    for i in range(n_points):
        row[detail_cols[mapping[i]]] = float(y_pred[i])
    return row


def _write_predict_result(
    conn,
    model_id: int,
    algorithm: int,
    predict_date: str,
    y_pred: np.ndarray,
    data_point: int = 96,
    data_type: int = 1,
) -> None:
    """Write prediction result to biz_price_model_predict_detail (idempotent).

    The mapping from prediction index to detail column depends on
    *data_point* (see ``get_detail_column_mapping``).

    *data_type* tracks the upstream ``correction_type`` 1:1:
      * 1 — prediction from raw boundary conditions
      * 2 — prediction from auto-corrected (stat_mean3) boundary
      * 3 — prediction from manually-corrected boundary

    Schema note — ``biz_price_model_predict_detail`` has a
    ``confidence_type smallint`` column that tags each row's role:

    =====  =================================
    value  meaning
    =====  =================================
    1      point prediction (price)
    2      upper confidence bound
    3      lower confidence bound
    =====  =================================

    Lasso is a point-estimate model and has no native prediction
    interval — we only write ``confidence_type = 1``.  The ensemble
    layer is expected to write rows ``2`` and ``3`` for the same
    ``(model_id, algorithm, data_date)`` later.

    Idempotency key intentionally does NOT include ``confidence_type``:
    a re-run of this writer for the same
    ``(model_id, algorithm, data_date, data_type)`` replaces all rows of
    the same correction source so stale ensemble snapshots can't outlive
    a fresh point prediction.  ``data_type`` is included so normal
    predictions (1), auto-corrected predictions (2), and manually
    corrected predictions (3) can coexist for the same prediction day.
    When ensemble writes its 2/3 rows it must use the same idempotency
    contract to keep the trio consistent.
    """
    row = _build_predict_row(
        model_id, algorithm, predict_date, y_pred,
        data_point=data_point, data_type=data_type, confidence_type=1,
    )
    df = pd.DataFrame([row])
    where = (
        f"model_id = {model_id} AND algorithm = {algorithm} "
        f"AND data_date = '{predict_date}' AND data_type = {data_type}"
    )
    delete_and_insert(conn, df, TABLE_PREDICT_DETAIL, where)
    logger.info(
        "预测结果已写入: %s (data_type=%d, confidence_type=1)",
        predict_date, data_type,
    )


def _write_predict_interval_result(
    conn,
    model_id: int,
    algorithm: int,
    predict_date: str,
    y_pred: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    data_point: int = 96,
    data_type: int = 1,
) -> None:
    """Write point/upper/lower prediction rows for ensemble models.

    Rows use confidence_type 1/2/3 for point/upper/lower respectively
    and share the same idempotency scope as the point writer:
    ``model_id + algorithm + data_date + data_type``.  The scope
    intentionally omits confidence_type so a re-run replaces the full
    trio atomically.
    """
    rows = [
        _build_predict_row(
            model_id, algorithm, predict_date, y_pred,
            data_point=data_point, data_type=data_type, confidence_type=1,
        ),
        _build_predict_row(
            model_id, algorithm, predict_date, y_upper,
            data_point=data_point, data_type=data_type, confidence_type=2,
        ),
        _build_predict_row(
            model_id, algorithm, predict_date, y_lower,
            data_point=data_point, data_type=data_type, confidence_type=3,
        ),
    ]
    df = pd.DataFrame(rows)
    where = (
        f"model_id = {model_id} AND algorithm = {algorithm} "
        f"AND data_date = '{predict_date}' AND data_type = {data_type}"
    )
    delete_and_insert(conn, df, TABLE_PREDICT_DETAIL, where)
    logger.info(
        "预测结果已写入: %s (data_type=%d, confidence_type=1/2/3)",
        predict_date, data_type,
    )


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

@dataclass
class PredictInputs:
    """Prediction-day inputs shared by the single-model and fusion paths."""

    base_params: Dict[str, str]
    model_config: Dict[str, Any]
    target_code: str
    time_slots: List[Dict[str, str]]
    feature_codes: List[str]
    data_point: int
    #: correction_type after the dayPrev downgrade rule (drives whether
    #: correction overrides are read)
    effective_correction_type: int
    #: original correction_type (1/2/3) — always used as the persist
    #: ``data_type`` so normal, auto-corrected and manual predictions keep
    #: distinct idempotency keys and never overwrite each other.
    data_type: int
    #: predict-day rows (correction overrides already applied for 2/3)
    raw_df: pd.DataFrame


def _assemble_predict_inputs(
    conn,
    model_id: int,
    predict_date: str,
    correction_type: int,
) -> PredictInputs:
    """Shared steps 1a-4b of ``run_predict`` (also reused by fusion path).

    Loads base params, model config, feature list, resolves *data_point*,
    loads the predict-day raw rows, and applies correction overrides for
    correction_type 2/3.
    """
    config = get_config()

    # Step 1a: Base params (for data_point)
    base_params = load_base_params(conn, model_id)

    # Step 2: Model config (target, time_slots, type)
    model_config = load_model_config(conn, model_id)
    target_code = model_config["target_code"]
    model_type = model_config["type"]

    # Auto boundary correction (correction_type=2, stat_mean3) only
    # applies to real-time price models (type='day'); day-ahead
    # (dayPrev) models are downgraded to raw input.  Manual
    # correction (correction_type=3) is supported for both 'day'
    # and 'dayPrev' models.
    effective_ct = correction_type
    if effective_ct == 2 and model_type != "day":
        logger.warning(
            "模型 type=%r 不支持自动边界修正 (stat_mean3)，correction_type %d -> 1",
            model_type, effective_ct,
        )
        effective_ct = 1

    # Step 3: Feature list
    feature_codes = load_feature_list(conn, model_id, exclude_code=target_code)
    all_codes = [target_code] + feature_codes

    # Resolve data_point — L1 base_params → L2 row.data_point → L3 default(96)
    row_dp = None
    need_probe = (
        not base_params
        or "point" not in base_params
        or not str(base_params.get("point", "")).strip().isdigit()
    )
    if need_probe:
        row_dp = probe_predict_row_data_point(conn, all_codes, predict_date)
    data_point = resolve_data_point(base_params, row_data_point=row_dp)

    # Step 4: Load prediction data
    raw_df = _load_predict_data(conn, all_codes, predict_date, data_point=data_point)

    # Step 4b: For correction_type 2/3, override the 5 mapped boundary
    # indices with rows from biz_price_model_predict_daily_detail.
    if effective_ct in (2, 3):
        overrides = _load_correction_overrides(
            conn, model_id, predict_date, effective_ct,
            data_point=data_point,
        )
        if overrides.empty:
            if effective_ct == 2:
                hint = "请先执行 scripts/correct_boundary.py"
            else:
                hint = "请先通过后端录入手动修正 (correction_type=3) 数据"
            raise ValueError(
                f"correction_type={effective_ct} 但 daily_detail 未找到"
                f" model_id={model_id} date={predict_date} 的修正行；{hint}"
            )
        # Keep only override rows whose forecast_code is part of
        # the configured 5-pair mapping — guards against rogue
        # daily_detail rows for unrelated index_codes.
        mapping = config.get_correction_index_map()
        if mapping:
            valid_codes = set(mapping.keys())
            overrides = overrides[
                overrides["index_code"].astype(str).isin(valid_codes)
            ]
        logger.info(
            "应用 correction_type=%d 修正：%d 行覆盖原始边界",
            effective_ct, len(overrides),
        )
        raw_df = _apply_correction_overrides(raw_df, overrides)

    return PredictInputs(
        base_params=base_params,
        model_config=model_config,
        target_code=target_code,
        time_slots=model_config["time_slots"],
        feature_codes=feature_codes,
        data_point=data_point,
        effective_correction_type=effective_ct,
        data_type=correction_type,
        raw_df=raw_df,
    )


def _predict_with_offline_model(
    model_id: int,
    load_algorithm: int,
    predict_date: str,
    correction_type: int = 1,
    dry_run: bool = False,
    write_algorithm: Optional[int] = None,
) -> None:
    """Offline-model prediction body shared by ``run_predict`` and the
    emergency LGBM fallback.

    Loads ``model/{model_id}_{load_algorithm}.pkl``, assembles inputs
    (correction 2/3 read path and dayPrev downgrade rule intact), builds
    and validates X, predicts, and writes under *write_algorithm*
    (defaults to *load_algorithm* — the emergency fallback passes
    ``-1`` so the result lands in the production slot).

    Raises on failure (model file missing / data invalid); callers
    decide between a failed result dict and trying the next fallback
    leg.
    """
    config = get_config()
    db_params = config.get_db_connection_params()
    write_alg = load_algorithm if write_algorithm is None else write_algorithm

    model_dir = os.path.join(
        os.path.dirname(__file__), "..", "..", "model",
    )
    model = load_model(model_id, load_algorithm, model_dir)

    with get_connection(db_params) as conn:
        # Steps 1a-4b: shared input assembly
        inputs = _assemble_predict_inputs(
            conn, model_id, predict_date, correction_type,
        )
        feature_codes = inputs.feature_codes

        # Step 5: Build X matrix
        X = build_X_from_raw(inputs.raw_df, feature_codes)

        # Step 6: Validate
        validate_predict_data(X, hint="请先执行 clean_data.py 对该日期做 ffill")

        if dry_run:
            logger.info(
                "[DRY-RUN] X=%s, 将预测 %d 个时刻点 (correction_type=%d)",
                X.shape, X.shape[0], inputs.effective_correction_type,
            )
            logger.info("[DRY-RUN] 将写入 %s 的预测结果", predict_date)
            return

        # Step 7: Predict
        if hasattr(model, "predict_interval"):
            y_pred, y_lower, y_upper = model.predict_interval(X)
            logger.info(
                "预测完成: %d 个时刻点 (data_point=%s, confidence_type=1/2/3)",
                len(y_pred), inputs.data_point,
            )
            _write_predict_interval_result(
                conn, model_id, write_alg, predict_date,
                y_pred, y_lower, y_upper,
                data_point=inputs.data_point,
                data_type=inputs.data_type,
            )
        else:
            y_pred = model.predict(X)
            logger.info(
                "预测完成: %d 个时刻点 (data_point=%s, confidence_type=1)",
                len(y_pred), inputs.data_point,
            )
            _write_predict_result(
                conn, model_id, write_alg, predict_date, y_pred,
                data_point=inputs.data_point,
                data_type=inputs.data_type,
            )


def run_predict(
    model_id: int,
    algorithm: int,
    predict_date: str,
    correction_type: int = 1,
    dry_run: bool = False,
) -> Dict[str, str]:
    """Main prediction orchestrator.

    Parameters
    ----------
    model_id : int
        Model ID from ``biz_price_model``.
    algorithm : int
        Algorithm type code (1 = Lasso, 2 = Ridge, ...).
    predict_date : str
        Date to predict in ``YYYY-MM-DD`` format.
    correction_type : int
        Source of the boundary-condition input features.  Drives both
        the read path and the ``data_type`` tag on the output row:

          * ``1`` — raw boundary conditions from ``biz_price_model_original_data``
          * ``2`` — auto-corrected boundary (stat_mean3) from ``biz_price_model_predict_daily_detail``
          * ``3`` — manually-corrected boundary from the same daily_detail table

        For ``2``/``3``, only the five indices listed in
        ``[correction_index_map]`` are overridden; other features still
        come from ``original_data``.  Auto-correction (``2``) only
        applies to real-time (``type='day'``) models; for day-ahead
        (``type='dayPrev'``) models ``2`` is silently downgraded to
        ``1``.  Manual correction (``3``) is supported for both ``day``
        and ``dayPrev`` models.
    dry_run : bool
        If True, compute everything but skip DB writes and prediction.

    Returns
    -------
    dict
        ``{"status": "success|failed", "errorMsg": "..."}``
    """
    if correction_type not in _VALID_CORRECTION_TYPES:
        return {
            "status": "failed",
            "errorMsg": (
                f"correction_type={correction_type} 非法，"
                f"必须是 {sorted(_VALID_CORRECTION_TYPES)} 之一"
            ),
        }

    # Runtime algorithms — no offline artifact, dedicated flows.
    if algorithm == -1:
        from src.serving.fusion_predictor import run_fusion_predict
        return run_fusion_predict(
            model_id, predict_date,
            correction_type=correction_type, dry_run=dry_run,
        )
    if algorithm == 7:
        from src.serving.fusion_predictor import run_short_predict
        if correction_type != 1:
            logger.warning(
                "算法 7（保序短期）使用原始日前披露值，correction_type=%d 不生效",
                correction_type,
            )
        return run_short_predict(model_id, predict_date, dry_run=dry_run)

    config = get_config()
    db_params = config.get_db_connection_params()
    result: Dict[str, str] = {"status": "success", "errorMsg": ""}

    try:
        _predict_with_offline_model(
            model_id, algorithm, predict_date,
            correction_type=correction_type, dry_run=dry_run,
        )

    except Exception as e:
        logger.exception("预测失败 model_id=%s", model_id)
        result = {"status": "failed", "errorMsg": str(e)}

    return result
