# -*- coding: utf-8 -*-
"""
Boundary-condition auto-correction orchestrator (stat_mean3).

Flow:
  1. Validate `biz_price_model.type == 'day'` (dayPrev short-circuits)
  2. Load forecast→actual index_code mapping from the active province ini
  3. Resolve data_point via the standard 3-layer fallback
  4. For each (forecast_code, actual_code) pair:
       a. Load forecast row for predict_date (source NULLS FIRST)
       b. Load last-3-day (forecast, actual) pairs (source NULLS FIRST)
       c. compute_stat_mean3_correction(forecast_today, history)
          — a pair with zero usable history is SKIPPED (writing an
          uncorrected copy would fake a correction), as is a pair whose
          predict-day forecast row is missing
  5. Write one row per surviving pair to biz_price_model_predict_daily_detail:
       data_type=2, correction_type=2, one row per index_code
     Idempotent per (model_id, data_date, correction_type, index_code).

Returns {"status": "success|failed", "errorMsg": "..."} — matching the
backend single-JSON-line contract.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import get_config
from src.common.logging import get_logger
from src.db.connection import get_connection
from src.db.data_rules import (
    get_relevant_data_columns,
    resolve_data_point,
)
from src.db.operations import delete_and_insert, query_to_dataframe
from src.db.schema import (
    TABLE_MODEL,
    TABLE_ORIGINAL,
    TABLE_PREDICT_DAILY_DETAIL,
    TABLE_TRAINING_ARITHMETIC_BASE,
)
from src.modeling.correction.stat_mean3 import compute_stat_mean3_correction
from src.modeling.correction.puwld_anomaly import detect_anomaly, resolve_index_codes_by_like
from src.modeling.strategies.registry import (
    DEFAULT_CORRECTION_STRATEGY,
    get_correction_strategy,
)
from src.modeling.correction.puwld_model import (
    build_feature_frame,
    ensure_model,
)

logger = get_logger("correct_boundary")

# How many history days to consider for stat_mean3 — matches docs/修正模块开发文档.md
_HISTORY_DAYS = 3
# Written into both data_type and correction_type for auto-correction rows
_AUTO_CORRECTION_TYPE = 2


# ---------------------------------------------------------------------------
# Model-level reads
# ---------------------------------------------------------------------------

def _read_model_type(conn, model_id: int) -> str:
    """Return ``biz_price_model.type`` for *model_id* (empty string if missing)."""
    sql = f"SELECT type FROM {TABLE_MODEL} WHERE id = {model_id}"
    df = query_to_dataframe(conn, sql)
    if df.empty:
        raise ValueError(f"模型 {model_id} 不存在")
    val = df.iloc[0]["type"]
    return "" if val is None else str(val)


def _read_base_params(conn, model_id: int) -> Dict[str, str]:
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


def _probe_data_point(conn, sample_code: str) -> Optional[object]:
    """Fetch a representative ``data_point`` from a single row in original_data."""
    sql = f"""
        SELECT data_point
        FROM {TABLE_ORIGINAL}
        WHERE index_code = '{sample_code}'
        ORDER BY data_date DESC
        LIMIT 1
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        return None
    return df.iloc[0]["data_point"]


# ---------------------------------------------------------------------------
# Per-index reads
# ---------------------------------------------------------------------------

def _load_row(
    conn,
    index_code: str,
    data_date: str,
    data_cols: List[str],
) -> Optional[np.ndarray]:
    """Load one row of values for *index_code* on *data_date*.

    Source-priority: ``source IS NULL`` preferred, ``source=1`` as
    fallback.  Returns ``None`` when neither variant exists.
    """
    cols_str = ", ".join(data_cols)
    sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code = '{index_code}'
          AND data_date = '{data_date}'
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date, source NULLS FIRST
        LIMIT 1
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        return None
    return pd.to_numeric(df.iloc[0].values, errors="coerce").astype(np.float64)


def _date_str(d: datetime) -> str:
    return d.strftime("%Y-%m-%d")


def _history_dates(predict_date: str, n: int = _HISTORY_DAYS) -> List[str]:
    """Return the *n* dates preceding *predict_date* in descending order (D-1, D-2, ...)."""
    d0 = datetime.strptime(predict_date, "%Y-%m-%d")
    return [_date_str(d0 - timedelta(days=k)) for k in range(1, n + 1)]


# ---------------------------------------------------------------------------
# Per-pair driver
# ---------------------------------------------------------------------------

def _correct_one_pair(
    conn,
    forecast_code: str,
    actual_code: str,
    predict_date: str,
    data_cols: List[str],
    history_filter=None,
) -> Optional[np.ndarray]:
    """Run stat_mean3 for a single (forecast, actual) index pair.

    Returns the corrected forecast array, or ``None`` when the pair must
    be skipped — either today's forecast row is missing, or no usable
    (forecast, actual) history exists for D-1~D-3.  With zero history
    stat_mean3 degenerates to a verbatim copy of the forecast; writing
    that as a "correction" row would silently fake a correction, so the
    pair is skipped instead.

    *history_filter* — optional ``callable(values) -> bool`` returning
    ``False`` when a history-day curve is anomalous and must be dropped
    from the error averaging (used by the puwld branch to keep collapsed
    disclosure days from polluting stat_mean3).
    """
    today = _load_row(conn, forecast_code, predict_date, data_cols)
    if today is None:
        logger.warning(
            "缺少 %s 在 %s 的日前预测行 — 跳过本对",
            forecast_code, predict_date,
        )
        return None

    history_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for d in _history_dates(predict_date):
        f_prev = _load_row(conn, forecast_code, d, data_cols)
        a_prev = _load_row(conn, actual_code, d, data_cols)
        if f_prev is None or a_prev is None:
            logger.info(
                "历史日 %s: forecast=%s actual=%s — 缺一不可，跳过该日",
                d,
                "OK" if f_prev is not None else "MISS",
                "OK" if a_prev is not None else "MISS",
            )
            continue
        if history_filter is not None and not (
            history_filter(f_prev) and history_filter(a_prev)
        ):
            logger.info("历史日 %s: 曲线判定异常，剔除出 stat_mean3 误差均值", d)
            continue
        history_pairs.append((f_prev, a_prev))

    if not history_pairs:
        logger.warning(
            "%s → %s: D-1~D-3 无任何可用历史（日前预测行或实际披露值缺失），"
            "跳过本对修正",
            forecast_code, actual_code,
        )
        return None

    logger.info(
        "%s → %s: 使用 %d 天历史进行 stat_mean3 修正",
        forecast_code, actual_code, len(history_pairs),
    )
    return compute_stat_mean3_correction(today, history_pairs)


# ---------------------------------------------------------------------------
# puwld (外来电) 异常检测 + LightGBM 模型修正分支
# ---------------------------------------------------------------------------

def _puwld_settings(config) -> Dict[str, Any]:
    """Return validated [puwld_correction] settings (empty dict = disabled)."""
    getter = getattr(config, "get_puwld_correction_settings", None)
    if getter is None:
        return {}
    try:
        settings = getter()
    except Exception:
        logger.warning("读取 [puwld_correction] 配置失败，puwld 模型修正关闭")
        return {}
    if not isinstance(settings, dict) or not settings.get("enabled"):
        return {}
    return settings


def _correct_puwld_pair(
    conn,
    forecast_code: str,
    predict_date: str,
    data_cols: List[str],
    settings: Dict[str, Any],
    dry_run: bool,
) -> Optional[np.ndarray]:
    """puwld 异常检测 + 模型修正。

    流程：当日预测行 → like 解析伴随指标 → 异常检测 → 命中时用
    LightGBM 模型（缺失则现场训练）重建 mask 命中的点。

    任一环节不满足（未检出异常 / 特征缺失 / 训练日不足 / 模型异常）
    均返回 ``None``，由调用方回退到原 stat_mean3 路径 —— 绝不让本
    分支导致整个 correct_boundary 失败。
    """
    try:
        today = _load_row(conn, forecast_code, predict_date, data_cols)
        if today is None:
            return None       # 缺行 — 交给 stat_mean3 路径统一 log+跳过

        feature_map = resolve_index_codes_by_like(
            conn, settings.get("feature_likes", []),
        )
        feature_values: Dict[str, np.ndarray] = {}
        for group, code in feature_map.items():
            vals = _load_row(conn, code, predict_date, data_cols)
            if vals is None:
                logger.warning("puwld 特征 %s(%s) 在 %s 无数据，该列缺席",
                               group, code, predict_date)
                continue
            feature_values[group] = vals

        is_bad, mask = detect_anomaly(
            today, feature_values.get(settings.get("load_group")), settings,
        )
        if not is_bad:
            logger.info("puwld %s 日前预测未检出异常，沿用 stat_mean3", predict_date)
            return None

        if not feature_values:
            logger.warning("puwld 异常但同日伴随指标全部缺失，回退 stat_mean3")
            return None

        model = ensure_model(
            conn, forecast_code, feature_map, data_cols,
            settings, predict_date, dry_run=dry_run,
        )
        if model is None:
            logger.warning("puwld 修正模型不可用，回退 stat_mean3")
            return None

        frame = build_feature_frame(predict_date, data_cols, feature_values)
        pred = model.predict(frame)
        corrected = np.where(mask, np.clip(pred, 0.0, None), today)
        logger.info(
            "puwld 异常修正完成: 模型替换 %d/%d 点 (修正后均值=%.0f)",
            int(mask.sum()), len(mask), float(np.nanmean(corrected)),
        )
        return corrected
    except Exception:
        logger.exception("puwld 模型修正异常，回退 stat_mean3")
        return None


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _write_correction(
    conn,
    model_id: int,
    predict_date: str,
    forecast_code: str,
    corrected: np.ndarray,
    data_cols: List[str],
) -> None:
    """Write one row to biz_price_model_predict_daily_detail (idempotent).

    Idempotency key: (model_id, data_date, correction_type, index_code).
    """
    row: Dict[str, Any] = {
        "model_id": model_id,
        "data_date": predict_date,
        "predict_date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "correction_type": _AUTO_CORRECTION_TYPE,
        "index_code": forecast_code,
    }
    n = min(len(corrected), len(data_cols))
    for i in range(n):
        val = corrected[i]
        if np.isfinite(val):
            row[data_cols[i]] = float(val)
        else:
            row[data_cols[i]] = None

    df = pd.DataFrame([row])
    where = (
        f"model_id = {model_id} "
        f"AND data_date = '{predict_date}' "
        f"AND correction_type = {_AUTO_CORRECTION_TYPE} "
        f"AND index_code = '{forecast_code}'"
    )
    delete_and_insert(conn, df, TABLE_PREDICT_DAILY_DETAIL, where)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_boundary_correction(
    model_id: int,
    predict_date: str,
    dry_run: bool = False,
) -> Dict[str, str]:
    """Compute and persist stat_mean3 boundary corrections for *predict_date*.

    Five rows are written to ``biz_price_model_predict_daily_detail``
    (one per ``(forecast_code, actual_code)`` pair from
    ``[correction_index_map]``).  Each row uses
    ``data_type = correction_type = 2``.

    For ``biz_price_model.type='dayPrev'`` models the function
    short-circuits with ``status='success'`` and an ``errorMsg``
    explaining the no-op — day-ahead price prediction has no
    operational benefit from boundary correction per the design doc.

    Parameters
    ----------
    model_id : int
        ``biz_price_model.id``.
    predict_date : str
        ``YYYY-MM-DD``.
    dry_run : bool
        If ``True``, compute everything but skip DB writes.

    Returns
    -------
    dict
        ``{"status": "success|failed", "errorMsg": "..."}``
    """
    config = get_config()
    db_params = config.get_db_connection_params()
    result: Dict[str, str] = {"status": "success", "errorMsg": ""}

    try:
        with get_connection(db_params) as conn:
            # Step 1: model type gate
            model_type = _read_model_type(conn, model_id)
            logger.info("模型 %s type=%r", model_id, model_type)
            if model_type != "day":
                msg = (
                    f"模型 type={model_type!r} 非 'day'，"
                    f"按设计不执行边界条件自动修正"
                )
                logger.info(msg)
                result["errorMsg"] = msg
                return result

            # Step 2: mapping
            mapping = config.get_correction_index_map()
            if not mapping:
                raise ValueError(
                    "[correction_index_map] 映射为空，"
                    "请检查 config/provinces/<省>.ini"
                )
            logger.info("映射: %d 对指标 — %s", len(mapping), mapping)

            # puwld 异常检测/模型修正配置（空 dict = 关闭）
            puwld_settings = _puwld_settings(config)
            if puwld_settings:
                strategy_name = str(
                    puwld_settings.get("strategy") or DEFAULT_CORRECTION_STRATEGY
                ).strip().lower()
                puwld_settings["strategy"] = strategy_name
                try:
                    get_correction_strategy(strategy_name)
                except ConfigError:
                    logger.warning(
                        "[puwld_correction] strategy=%s 未注册，模型修正分支关闭，仅回退 stat_mean3",
                        strategy_name,
                    )
                    puwld_settings["enabled"] = False
            puwld_like = str(puwld_settings.get("target_like", "")) if puwld_settings else ""

            # Step 3: resolve data_point
            base_params = _read_base_params(conn, model_id)
            need_probe = (
                not base_params
                or "point" not in base_params
                or not str(base_params.get("point", "")).strip().isdigit()
            )
            row_dp = None
            if need_probe:
                # Probe via the first forecast_code in the mapping
                sample_code = next(iter(mapping.keys()))
                row_dp = _probe_data_point(conn, sample_code)
            data_point = resolve_data_point(base_params, row_data_point=row_dp)
            data_cols = get_relevant_data_columns(data_point)
            logger.info("data_point=%d (%d 列)", data_point, len(data_cols))

            # Step 4 + 5: per-pair correct + write
            written = 0
            for forecast_code, actual_code in mapping.items():
                is_puwld = bool(puwld_like) and puwld_like in forecast_code
                corrected = None
                history_filter = None
                if is_puwld:
                    # 异常日走模型重建；未检出/失败时返回 None 回退 stat_mean3
                    corrected = _correct_puwld_pair(
                        conn, forecast_code, predict_date, data_cols,
                        puwld_settings, dry_run,
                    )
                    # stat_mean3 回退时同步剔除塌陷的历史日，避免污染误差均值
                    history_filter = lambda vals: not detect_anomaly(
                        vals, None, puwld_settings,
                    )[0]
                if corrected is None:
                    corrected = _correct_one_pair(
                        conn, forecast_code, actual_code, predict_date, data_cols,
                        history_filter=history_filter,
                    )
                if corrected is None:
                    continue
                if dry_run:
                    logger.info(
                        "[DRY-RUN] 跳过写入 %s (修正后均值=%.4f)",
                        forecast_code,
                        float(np.nanmean(corrected)) if corrected.size else 0.0,
                    )
                    written += 1
                    continue
                _write_correction(
                    conn, model_id, predict_date, forecast_code,
                    corrected, data_cols,
                )
                written += 1

            logger.info("边界修正完成：写入/计算 %d 项指标", written)
            if written == 0:
                # No pair produced a real correction — either the predict-day
                # forecast rows are missing, or D-1~D-3 history (forecast or
                # actual disclosure) is absent for every mapped pair.
                raise ValueError(
                    f"预测日 {predict_date} 所有映射指标均未产生修正结果："
                    f"日前预测行或 D-1~D-3 历史（预测值+实际披露值）缺失"
                )

    except Exception as e:
        logger.exception("边界修正失败 model_id=%s date=%s", model_id, predict_date)
        result = {"status": "failed", "errorMsg": str(e)}

    return result
