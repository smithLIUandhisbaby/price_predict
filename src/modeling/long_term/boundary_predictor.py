# -*- coding: utf-8 -*-
"""Long-term boundary-condition predictor.

For D+2~D+7 prediction, boundary conditions (input features) are not yet
available on day D.  The five configured mid/long-term boundary indicators are
predicted independently with simple mathematical methods (mean3/mean7/etc.).
Other selected features keep the legacy compatibility behavior: copy the most
recent available historical value.

Flow:
  1. Read feature list from ``biz_price_model_src_index`` (actual_selected=true)
  2. Resolve data_point via the standard 3-layer fallback
  3. Resolve five configured mid/long boundary index_codes
  4. For each D+k (k=2..7):
       For each feature index_code:
         a. If it is configured, compute a curve from history up to D only
         b. Otherwise, copy the most recent historical row up to D
         c. Write the values as D+k's boundary condition
  5. One row per (model_id, data_date=D+k, index_code)

Idempotency key: (model_id, data_date, index_code).

TODO: SQL queries in this module use f-string interpolation (project-wide
convention).  Consider migrating to parameterized queries as a cross-cutting
improvement to reduce injection risk, even though current inputs are internally
sourced and low-risk.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import psycopg2
import re

from src.common.config import get_config
from src.common.errors import (
    ConfigError,
    DataMissingException,
    FeatureValidationError,
)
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
    TABLE_PREDICT_DAILY_LONG_DETAIL,
    TABLE_SRC_INDEX,
    TABLE_TRAINING_ARITHMETIC_BASE,
)
from src.modeling.long_term.boundary_data import (
    load_history_rows,
    normalize_history,
    series_from_curve,
)
from src.modeling.long_term.boundary_methods import compute_boundary_curve
from src.modeling.long_term.boundary_strategies import try_weather_boundary
from src.modeling.long_term.boundary_resolver import (
    invert_boundary_index_map,
    resolve_boundary_index_map,
)

logger = get_logger("predict_boundary")

# How many days ahead to predict (D+2 through D+7)
_FORWARD_DAYS = list(range(2, 8))

# Historical lookback for independent boundary-indicator methods.  35 days is
# enough for 7-day means and four prior same-weekday observations.
_HISTORY_LOOKBACK_DAYS = 35


def _require_method(method_map, group_code: str, kind: str) -> str:
    """Return the configured method for a boundary group or raise ConfigError.

    No province defaults live here: a missing entry means the province config
    is incomplete and must fail loudly.
    """
    value = method_map.get(group_code)
    if not value:
        raise ConfigError(
            f"中长期边界指标 {group_code} 缺少{kind}方法配置"
            "（[mid_long_boundary_method] / 回退方法）"
        )
    return value


# ---------------------------------------------------------------------------
# Model-level reads
# ---------------------------------------------------------------------------

def _read_model_config(conn, model_id: int) -> Dict[str, Any]:
    sql = f"""
        SELECT id, target_index_code, type
        FROM {TABLE_MODEL}
        WHERE id = {model_id}
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        raise DataMissingException(f"模型 {model_id} 不存在")
    row = df.iloc[0]
    return {
        "target_code": row["target_index_code"],
        "type": "" if row["type"] is None else str(row["type"]),
    }


def _read_feature_list(conn, model_id: int) -> List[str]:
    sql = f"""
        SELECT index_code
        FROM {TABLE_SRC_INDEX}
        WHERE model_id = {model_id}
          AND actual_selected = true
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        raise FeatureValidationError(f"模型 {model_id}: 无 actual_selected=true 的特征")
    return df["index_code"].tolist()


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

def _load_latest_value_up_to(
    conn,
    index_code: str,
    cutoff_date: str,
    data_cols: List[str],
) -> Optional[pd.Series]:
    """Load the most recent row for *index_code* up to *cutoff_date* (inclusive).

    *cutoff_date* MUST be the trigger date D — never a future target date
    D+k — so the boundary predictor only ever copies values that were
    actually observable on D.  Filtering by the future date would let
    any stray future-dated row (test fixtures, manual backfills) be
    "borrowed" as a same-day value, polluting the boundary.

    Returns the row with the latest ``data_date <= cutoff_date`` (preferring
    ``source IS NULL`` over ``source = 1``), or ``None`` when no history exists.
    """
    cols_str = ", ".join(data_cols)
    sql = f"""
        SELECT DISTINCT ON (index_code)
               index_code, data_date, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code = '{index_code}'
          AND data_date <= '{cutoff_date}'
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date DESC, source NULLS FIRST
        LIMIT 1
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        return None
    return df.iloc[0]


# ---------------------------------------------------------------------------
# Computed indicator helpers
# ---------------------------------------------------------------------------

def _parse_computed_formula(formula: str) -> List[tuple]:
    """Parse ``a - b + c`` into ``[(+1, 'a'), (-1, 'b'), (+1, 'c')]``."""
    parts = re.split(r"\s*([+-])\s*", formula.strip())
    terms: List[tuple] = []
    sign = 1
    for part in parts:
        if part == "+":
            sign = 1
        elif part == "-":
            sign = -1
        elif part.strip():
            terms.append((sign, part.strip()))
            sign = 1
    return terms


def _get_curve_from_row(row: dict, data_cols: List[str]) -> np.ndarray:
    """Extract the data curve from a pending-row dict."""
    return np.array(
        [row.get(col, np.nan) for col in data_cols], dtype=float
    )


def _compute_derived_curve(
    conn,
    terms: List[tuple],
    target_date: str,
    predict_date: str,
    full_boundary_map: Dict[str, str],
    row_lookup: Dict[tuple, dict],
    data_cols: List[str],
    method_map: Dict[str, str],
    fallback_map: Dict[str, str],
) -> Optional[np.ndarray]:
    """Compute a derived indicator from its sub-indicator curves.

    Sub-indicators already predicted (in *row_lookup*) are reused; those not
    yet predicted (e.g. a non-feature sub-indicator) are predicted here with the
    statistical method and cached in *row_lookup* for reuse by other
    computed indicators.
    """
    result: Optional[np.ndarray] = None
    for sign, sub_group in terms:
        sub_idx = full_boundary_map.get(sub_group)
        if sub_idx is None:
            logger.warning("计算指标: 子指标 %s 不在配置中", sub_group)
            return None

        key = (target_date, sub_idx)
        row = row_lookup.get(key)
        if row is not None:
            curve = _get_curve_from_row(row, data_cols)
        else:
            history = load_history_rows(
                conn, sub_idx, predict_date,
                _HISTORY_LOOKBACK_DAYS, data_cols,
            )
            history = normalize_history(history, data_cols)
            prediction = compute_boundary_curve(
                history, target_date, data_cols,
                _require_method(method_map, sub_group, "预测"),
                _require_method(fallback_map, sub_group, "回退"),
            )
            if prediction is None:
                logger.warning(
                    "计算指标: 子指标 %s(%s) %s 无足够历史数据",
                    sub_group, sub_idx, target_date,
                )
                return None
            curve = prediction.curve
            # Cache for reuse (not added to pending_rows - not a feature)
            cached = _build_boundary_row(
                0, target_date, predict_date, sub_idx,
                series_from_curve(0, target_date, predict_date, sub_idx, curve, data_cols),
                data_cols,
            )
            row_lookup[key] = cached

        if result is None:
            result = sign * curve
        else:
            result = result + sign * curve

    return result


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _build_boundary_row(
    model_id: int,
    target_date: str,
    predict_date: str,
    index_code: str,
    values: pd.Series,
    data_cols: List[str],
) -> Dict[str, Any]:
    """Build one boundary-condition row dict for predict_daily_long_detail."""
    row: Dict[str, Any] = {
        "model_id": model_id,
        "data_date": target_date,
        "predict_date": predict_date,
        "index_code": index_code,
    }
    for col in data_cols:
        if col in values.index:
            val = values[col]
            if pd.isna(val):
                row[col] = None
            else:
                row[col] = float(val)
    return row


def _flush_boundary_rows(
    conn,
    model_id: int,
    rows: List[Dict[str, Any]],
) -> None:
    """Flush accumulated boundary rows to DB in one transaction.

    Deletes all existing rows for (model_id, data_date) pairs present in
    *rows*, then inserts the new rows.  This ensures atomicity — either all
    rows are written or none.
    """
    if not rows:
        return

    # Collect distinct (data_date) values to build the WHERE clause.
    dates = sorted({r["data_date"] for r in rows})
    dates_sql = ", ".join(f"'{d}'" for d in dates)
    where = f"model_id = {model_id} AND data_date IN ({dates_sql})"

    df = pd.DataFrame(rows)
    delete_and_insert(conn, df, TABLE_PREDICT_DAILY_LONG_DETAIL, where)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_boundary_prediction(
    model_id: int,
    predict_date: str,
    dry_run: bool = False,
) -> Dict[str, str]:
    """Predict boundary conditions for D+2~D+7.

    Configured mid/long boundary indicators use independent mathematical
    prediction.  Other selected features use latest-value copy for backwards
    compatibility with the existing long-term predictor.

    Parameters
    ----------
    model_id : int
        ``biz_price_model.id``.
    predict_date : str
        Day D in ``YYYY-MM-DD`` format.  D+2 through D+7 will be predicted.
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
            # Step 1: model config
            model_config = _read_model_config(conn, model_id)
            logger.info("模型 %s type=%r", model_id, model_config["type"])

            # Step 2: feature list (all features = boundary conditions to predict)
            feature_codes = _read_feature_list(conn, model_id)
            logger.info("边界条件指标 (%d): %s", len(feature_codes), feature_codes)

            # Step 3: resolve data_point
            base_params = _read_base_params(conn, model_id)
            need_probe = (
                not base_params
                or "point" not in base_params
                or not str(base_params.get("point", "")).strip().isdigit()
            )
            row_dp = None
            if need_probe:
                row_dp = _probe_data_point(conn, feature_codes[0])
            data_point = resolve_data_point(base_params, row_data_point=row_dp)
            data_cols = get_relevant_data_columns(data_point)
            logger.info("data_point=%d (%d 列)", data_point, len(data_cols))

            # Step 4: compute D+2~D+7 dates
            d0 = datetime.strptime(predict_date, "%Y-%m-%d")
            forward_dates = [_date_str(d0 + timedelta(days=k)) for k in _FORWARD_DAYS]
            logger.info("预测日期: %s", forward_dates)

            # Step 5: load configured independent boundary indicators.
            boundary_map = resolve_boundary_index_map(config)
            index_to_group = invert_boundary_index_map(boundary_map)
            method_map = config.get_mid_long_boundary_method_map()
            fallback_map = config.get_mid_long_boundary_fallback_method_map()
            selected_boundary = sorted(set(feature_codes).intersection(index_to_group))
            logger.info(
                "中长期独立预测指标 (%d): %s",
                len(selected_boundary), selected_boundary,
            )

            # Step 6: for each (date, index_code), independently predict configured
            # indicators; copy latest observable history for other features.
            # Rows are collected in memory and flushed in one transaction at the end
            # to ensure atomicity — either all D+2~D+7 rows are written or none.
            computed_map = config.get_computed_boundary_formula_map()
            full_boundary_map = config.get_mid_long_boundary_index_map()
            pending_rows: List[Dict[str, Any]] = []
            independent_count = 0
            copied_count = 0
            weather_count = 0
            for k, target_date in zip(_FORWARD_DAYS, forward_dates):
                for idx_code in feature_codes:
                    group_code = index_to_group.get(idx_code)
                    if group_code and group_code in computed_map:
                        continue
                    weather_curve = try_weather_boundary(
                        conn, idx_code, predict_date, target_date, data_point,
                    )
                    if weather_curve is not None:
                        values = series_from_curve(
                            model_id, target_date, predict_date,
                            idx_code, weather_curve, data_cols,
                        )
                        if dry_run:
                            logger.info(
                                "[DRY-RUN] 天气预测 %s %s: %d 点 均值=%.4f",
                                idx_code, target_date, len(weather_curve),
                                float(np.nanmean(weather_curve)),
                            )
                        else:
                            pending_rows.append(_build_boundary_row(
                                model_id, target_date, predict_date,
                                idx_code, values, data_cols,
                            ))
                        weather_count += 1
                        continue
                    if group_code:
                        history = load_history_rows(
                            conn, idx_code, predict_date,
                            _HISTORY_LOOKBACK_DAYS, data_cols,
                        )
                        history = normalize_history(history, data_cols)
                        prediction = compute_boundary_curve(
                            history,
                            target_date,
                            data_cols,
                            _require_method(method_map, group_code, "预测"),
                            _require_method(fallback_map, group_code, "回退"),
                            forward_day=k,
                        )
                        if prediction is None:
                            logger.warning(
                                "指标 %s(%s) 在 %s 前无足够历史数据 — 跳过 %s",
                                group_code, idx_code, predict_date, target_date,
                            )
                            continue

                        values = series_from_curve(
                            model_id, target_date, predict_date,
                            idx_code, prediction.curve, data_cols,
                        )
                        if dry_run:
                            logger.info(
                                "[DRY-RUN] 独立预测 %s(%s) %s: method=%s history=%d mean=%.4f",
                                group_code, idx_code, target_date,
                                prediction.method_used, len(history),
                                float(np.nanmean(prediction.curve)),
                            )
                        else:
                            pending_rows.append(_build_boundary_row(
                                model_id, target_date, predict_date,
                                idx_code, values, data_cols,
                            ))
                        independent_count += 1
                        continue

                    # Compatibility path: cutoff_date is always trigger date D —
                    # never the future target D+k — so this does not leak future data.
                    latest = _load_latest_value_up_to(
                        conn, idx_code, predict_date, data_cols,
                    )
                    if latest is None:
                        logger.warning(
                            "指标 %s 在 %s 之前无可用数据 — 跳过 %s",
                            idx_code, predict_date, target_date,
                        )
                        continue

                    if dry_run:
                        logger.info(
                            "[DRY-RUN] 兼容填充 %s %s: 复用 %s 的值",
                            idx_code, target_date, latest.get("data_date", "?"),
                        )
                    else:
                        pending_rows.append(_build_boundary_row(
                            model_id, target_date, predict_date,
                            idx_code, latest, data_cols,
                        ))
                    copied_count += 1

            # Step 6b: compute derived indicators (formula from config)
            computed_count = 0
            if computed_map:
                row_lookup: Dict[tuple, dict] = {}
                for r in pending_rows:
                    row_lookup[(r["data_date"], r["index_code"])] = r

                for group_code, formula in computed_map.items():
                    idx_code = full_boundary_map.get(group_code)
                    if idx_code is None or idx_code not in feature_codes:
                        continue
                    terms = _parse_computed_formula(formula)
                    for target_date in forward_dates:
                        curve = _compute_derived_curve(
                            conn, terms, target_date, predict_date,
                            full_boundary_map, row_lookup, data_cols,
                            method_map, fallback_map,
                        )
                        if curve is not None:
                            values = series_from_curve(
                                model_id, target_date, predict_date,
                                idx_code, curve, data_cols,
                            )
                            row_dict = _build_boundary_row(
                                model_id, target_date, predict_date,
                                idx_code, values, data_cols,
                            )
                            key = (target_date, idx_code)
                            if key in row_lookup:
                                row_lookup[key].update(row_dict)
                            else:
                                pending_rows.append(row_dict)
                                row_lookup[key] = row_dict
                            computed_count += 1
                        else:
                            logger.warning(
                                "计算指标 %s(%s) %s 计算失败，保留统计方法预测",
                                group_code, idx_code, target_date,
                            )

            written = independent_count + copied_count + weather_count + computed_count
            logger.info(
                "边界条件计算完成：共 %d 行（独立预测 %d，兼容填充 %d，天气驱动 %d，计算覆盖 %d）",
                written, independent_count, copied_count, weather_count, computed_count,
            )
            if written == 0:
                raise DataMissingException("所有边界条件指标均无可用历史数据")

            if not dry_run and pending_rows:
                _flush_boundary_rows(conn, model_id, pending_rows)
                logger.info("已批量写入 %d 行到 DB", len(pending_rows))

    except ConfigError as e:
        logger.error("配置错误 model_id=%s date=%s: %s", model_id, predict_date, e)
        result = {"status": "failed", "errorMsg": f"配置错误: {e}"}
    except (DataMissingException, FeatureValidationError) as e:
        logger.error("数据验证失败 model_id=%s date=%s: %s", model_id, predict_date, e)
        result = {"status": "failed", "errorMsg": str(e)}
    except psycopg2.Error as e:
        logger.exception("数据库操作失败 model_id=%s date=%s", model_id, predict_date)
        result = {"status": "failed", "errorMsg": f"数据库错误: {e}"}
    except Exception as e:
        logger.exception("边界条件预测失败 model_id=%s date=%s", model_id, predict_date)
        result = {"status": "failed", "errorMsg": str(e)}

    return result


def _date_str(d: datetime) -> str:
    return d.strftime("%Y-%m-%d")
