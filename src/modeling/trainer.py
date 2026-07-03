# -*- coding: utf-8 -*-
"""
Model training orchestrator for electricity price prediction.

Flow (matching docs/模型训练说明.md):
  1. Read training base params (biz_price_model_training_arithmetic_base)
  2. Read model config (biz_price_model: target_index_code, time_slots)
  3. Read feature list (biz_price_model_src_index, actual_selected=true)
  4. Load data from biz_arithmetic_relevance_original_data
  5. Build X, y datasets (each 15-min time point = one sample)
  6. Split train/test by chronological date order
  7. Create model via algorithm factory
  8. Train model, record loss curve → INSERT loss_curve
  9. Predict on test set, compute selfdefine_smape → accuracy
  10. Write results to training + training_detail tables
  11. Re-train on all data (train + test)
  12. Save model to model/ directory

Returns: {"status":"success|failed","errorMsg":"成功为空|失败原因"}
"""

from __future__ import annotations

import os
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import get_config
from src.common.db_logger import TrainingLogger
from src.common.logging import get_logger
from src.common.metrics import selfdefine_smape
from src.common.kit import parse_time_slots
from src.db.connection import get_connection
from src.db.data_rules import (
    get_all_columns,
    get_training_detail_columns,
    get_relevant_data_columns,
    get_detail_column_mapping,
    resolve_data_point,
    validate_data_point,
)
from src.db.operations import (
    insert_dataframe,
    delete_where,
    delete_and_insert,
    query_to_dataframe,
)
from src.db.schema import (
    TABLE_MODEL,
    TABLE_SRC_INDEX,
    TABLE_ORIGINAL,
    TABLE_TRAINING,
    TABLE_TRAINING_DETAIL,
    TABLE_TRAINING_LOSS_CURVE,
    TABLE_TRAINING_ARITHMETIC_BASE,
    build_time_condition,
)
from src.modeling.models import (
    ALGORITHM_NAMES,
    create_model as _factory_create_model,
)

logger = get_logger("trainer")

# ---------------------------------------------------------------------------
# Algorithm registry
# ---------------------------------------------------------------------------


def _create_model(algorithm: int, params: Dict[str, Any]) -> Any:
    """Factory: create a model instance by algorithm type code.

    Kept as a thin wrapper for existing tests/imports; the single source
    of truth lives in ``src.modeling.models.create_model``.
    """
    return _factory_create_model(algorithm, params)


# ---------------------------------------------------------------------------
# Step 1: Read base params
# ---------------------------------------------------------------------------

def _read_base_params(conn, model_id: int) -> Dict[str, str]:
    """Read training base params from biz_price_model_training_arithmetic_base.

    Returns a dict mapping ``para_name`` → ``para_value``.  Missing keys
    are filled with sensible defaults so callers never get KeyError.
    """
    sql = f"""
        SELECT para_name, para_value
        FROM {TABLE_TRAINING_ARITHMETIC_BASE}
        WHERE model_id = {model_id}
    """
    df = query_to_dataframe(conn, sql)
    params: Dict[str, str] = {}
    for _, row in df.iterrows():
        params[row["para_name"]] = row["para_value"]

    # Sensible defaults for keys the table may not define
    defaults = {
        "train_ratio": "0.8",
        "test_ratio": "0.2",
        "train_split": "0.8",
        "test_split": "0.2",
        "alpha": "0.01",
        "max_iter": "200",
        "iter_step": "10",
    }
    for k, v in defaults.items():
        params.setdefault(k, v)

    # Normalise: some deployments use train_split/test_split instead of
    # train_ratio/test_ratio.  Prefer the _ratio keys but fall back.
    if params.get("train_ratio") == "0.8" and params.get("train_split") != "0.8":
        params["train_ratio"] = params["train_split"]
    if params.get("test_ratio") == "0.2" and params.get("test_split") != "0.2":
        params["test_ratio"] = params["test_split"]

    logger.info("Base params loaded (model_id=%s): %s", model_id, params)
    return params


# ---------------------------------------------------------------------------
# Step 2: Read model config
# ---------------------------------------------------------------------------

def _read_model_config(conn, model_id: int) -> Dict[str, Any]:
    """Read target_index_code and time_slots from biz_price_model."""
    sql = f"""
        SELECT id, target_index_code, time_slots
        FROM {TABLE_MODEL}
        WHERE id = {model_id}
    """
    df = pd.read_sql_query(sql, conn)
    if df.empty:
        raise ValueError(f"Model {model_id} not found in {TABLE_MODEL}")

    row = df.iloc[0]
    target_code = row["target_index_code"]
    time_slots = parse_time_slots(row["time_slots"])

    if not target_code:
        raise ValueError(f"Model {model_id}: target_index_code is empty")
    if not time_slots:
        raise ValueError(f"Model {model_id}: time_slots is empty")

    logger.info(
        "Model config: target=%s, time_slots=%d segments",
        target_code,
        len(time_slots),
    )
    return {"target_code": target_code, "time_slots": time_slots}


# ---------------------------------------------------------------------------
# Step 3: Read feature list
# ---------------------------------------------------------------------------

def _read_feature_list(
    conn, model_id: int, exclude_code: Optional[str] = None,
) -> List[str]:
    """Read feature index_codes from biz_price_model_src_index (actual_selected=true).

    When *exclude_code* is provided (typically the model's
    ``target_index_code``), any feature matching it is silently removed.
    This prevents the target variable from leaking into the feature matrix.
    """
    sql = f"""
        SELECT index_code
        FROM {TABLE_SRC_INDEX}
        WHERE model_id = {model_id}
          AND actual_selected = true
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        raise ValueError(
            f"Model {model_id}: no features with actual_selected=true"
        )

    feature_codes = df["index_code"].tolist()
    if exclude_code and exclude_code in feature_codes:
        feature_codes.remove(exclude_code)
        logger.info(
            "目标指标 %s 已从特征列表中排除（防止数据泄漏）", exclude_code,
        )
    logger.info("Feature codes (%d): %s", len(feature_codes), feature_codes)
    return feature_codes


# ---------------------------------------------------------------------------
# Step 4: Load data
# ---------------------------------------------------------------------------

def _probe_target_row_data_point(
    conn,
    target_code: str,
    time_slots: List[Dict[str, str]],
) -> Optional[object]:
    """Fetch the target index row ``data_point`` within *time_slots*.

    Training-detail output represents target-price predictions, so the
    target index's cadence is authoritative when explicit ``point`` is not
    configured.  Feature rows may use a finer cadence (e.g. 96-point weather
    or boundary data) but must not decide where target predictions land.
    """
    time_cond = build_time_condition(time_slots)
    sql = f"""
        SELECT data_point
        FROM {TABLE_ORIGINAL}
        WHERE index_code = '{target_code}'
          AND ({time_cond})
          AND (source IS NULL OR source = 1)
        ORDER BY data_date DESC, source NULLS FIRST
        LIMIT 1
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        return None
    return df.iloc[0]["data_point"]


def _probe_row_data_point(
    conn,
    index_codes: List[str],
    time_slots: List[Dict[str, str]],
) -> Optional[object]:
    """Fetch the ``data_point`` value from one representative row.

    Kept for backwards-compatible imports/tests.  New training cadence
    resolution should call :func:`_probe_target_row_data_point` so output
    placement follows the target index, not arbitrary feature rows.
    """
    time_cond = build_time_condition(time_slots)
    codes_in = ", ".join(f"'{c}'" for c in index_codes)
    sql = f"""
        SELECT data_point
        FROM {TABLE_ORIGINAL}
        WHERE index_code IN ({codes_in})
          AND ({time_cond})
          AND (source IS NULL OR source = 1)
        ORDER BY data_date DESC, source NULLS FIRST
        LIMIT 1
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        return None
    return df.iloc[0]["data_point"]


def _load_data(
    conn, index_codes: List[str], time_slots: List[Dict[str, str]],
    data_point: int = 96,
) -> pd.DataFrame:
    """Load data from the source table for all *index_codes* within *time_slots*.

    Only the relevant columns for the given *data_point* are selected
    (e.g. 48 columns for 48-point data, 96 columns for 96-point data).

    Source-priority rule: for each ``(index_code, data_date)`` pair we
    prefer the real-value row (``source IS NULL``) and fall back to the
    manually-cleaned row (``source = 1``) only when the real row is
    missing.  Implemented via ``DISTINCT ON`` with
    ``ORDER BY ... source NULLS FIRST``.

    Returns a DataFrame with columns: ``index_code, data_date, <data cols>``.
    """
    data_cols = get_relevant_data_columns(data_point)
    cols_str = ", ".join(data_cols)
    time_cond = build_time_condition(time_slots)
    codes_in = ", ".join(f"'{c}'" for c in index_codes)

    sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               index_code, data_date, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code IN ({codes_in})
          AND ({time_cond})
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date, source NULLS FIRST
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        raise ValueError("No data loaded from source table")

    logger.info("Loaded %d rows of data (data_point=%s)", len(df), data_point)
    return df


# ---------------------------------------------------------------------------
# Step 5: Build X, y datasets
# ---------------------------------------------------------------------------

def build_X_from_raw(
    raw_df: pd.DataFrame,
    feature_codes: List[str],
) -> np.ndarray:
    """Build feature matrix X from wide-format clean data.

    Each 15-minute time point becomes one sample.  Data is melted to
    long format, pivoted so each index_code is a column, then converted
    to numpy.  This is the same transform used during training.
    """
    data_cols = get_all_columns()
    existing_data_cols = [c for c in data_cols if c in raw_df.columns]

    melted = raw_df.melt(
        id_vars=["index_code", "data_date"],
        value_vars=existing_data_cols,
        var_name="time_slot",
        value_name="value",
    )
    melted["value"] = pd.to_numeric(melted["value"], errors="coerce")

    pivoted = melted.pivot_table(
        index=["data_date", "time_slot"],
        columns="index_code",
        values="value",
    ).reset_index()

    feature_cols = [c for c in feature_codes if c in pivoted.columns]
    return pivoted[feature_cols].values.astype(np.float64)


def _build_datasets(
    raw_df: pd.DataFrame,
    target_code: str,
    feature_codes: List[str],
    return_time_slots: bool = False,
):
    """Build X, y, date arrays, and optionally exact time-slot arrays.

    Each target time point becomes one sample.  Data is melted to long
    format, pivoted so each index_code is a column, then converted to
    numpy arrays.  When ``return_time_slots`` is true, the caller also gets
    the original ``dataXXXX`` slot per sample so prediction regrouping can
    write back to the target index's exact cadence rather than relying on
    per-date row counts.
    """
    data_cols = get_all_columns()
    slot_order = {col: i for i, col in enumerate(data_cols)}
    existing_data_cols = [c for c in data_cols if c in raw_df.columns]

    # Melt: one row per (index_code, data_date, time_slot)
    melted = raw_df.melt(
        id_vars=["index_code", "data_date"],
        value_vars=existing_data_cols,
        var_name="time_slot",
        value_name="value",
    )

    # Convert to numeric (source columns are character varying)
    melted["value"] = pd.to_numeric(melted["value"], errors="coerce")

    # Pivot: columns = index_codes, rows = (data_date, time_slot)
    pivoted = melted.pivot_table(
        index=["data_date", "time_slot"],
        columns="index_code",
        values="value",
    ).reset_index()
    pivoted["_slot_order"] = pivoted["time_slot"].map(slot_order)
    pivoted = pivoted.sort_values(["data_date", "_slot_order"]).drop(
        columns=["_slot_order"],
    )

    # Drop rows where target or any feature is NaN
    all_codes = [target_code] + feature_codes
    existing_codes = [c for c in all_codes if c in pivoted.columns]
    pivoted = pivoted.dropna(subset=existing_codes)

    if pivoted.empty:
        raise ValueError("No valid samples after NaN removal")

    feature_cols = [c for c in feature_codes if c in pivoted.columns]
    if target_code not in pivoted.columns:
        raise ValueError(f"Target code '{target_code}' not found in pivoted data")

    X = pivoted[feature_cols].values.astype(np.float64)
    y = pivoted[target_code].values.astype(np.float64)
    dates = pivoted["data_date"].values
    time_slots = pivoted["time_slot"].values

    logger.info("Dataset built: X=%s, y=%s", X.shape, y.shape)
    if return_time_slots:
        return X, y, dates, time_slots
    return X, y, dates


# ---------------------------------------------------------------------------
# Step 6: Split train/test (chronological by date)
# ---------------------------------------------------------------------------

def _split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    dates: np.ndarray,
    train_ratio: float,
    time_slots: Optional[np.ndarray] = None,
):
    """Split into train/test sets by chronological date order.

    Time-series data must not be randomly shuffled — earlier dates go to
    train, later dates go to test.  When *time_slots* is supplied, split it
    with the same masks and append ``slots_train`` / ``slots_test`` to the
    return tuple.
    """
    unique_dates = sorted(set(str(d)[:10] for d in dates))
    n_dates = len(unique_dates)
    n_train_dates = max(1, int(n_dates * train_ratio))

    train_date_set = set(unique_dates[:n_train_dates])
    test_date_set = set(unique_dates[n_train_dates:])

    train_mask = np.array([str(d)[:10] in train_date_set for d in dates])
    test_mask = np.array([str(d)[:10] in test_date_set for d in dates])

    X_train = X[train_mask]
    y_train = y[train_mask]
    dates_train = dates[train_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]
    dates_test = dates[test_mask]

    logger.info(
        "Split: train=%d samples (%d dates), test=%d samples (%d dates)",
        len(X_train), n_train_dates, len(X_test), n_dates - n_train_dates,
    )
    if time_slots is None:
        return X_train, X_test, y_train, y_test, dates_train, dates_test

    slots_arr = np.asarray(time_slots)
    return (
        X_train, X_test, y_train, y_test, dates_train, dates_test,
        slots_arr[train_mask], slots_arr[test_mask],
    )


# ---------------------------------------------------------------------------
# Loss curve helpers
# ---------------------------------------------------------------------------

def _write_loss_curve(
    conn,
    model_id: int,
    algorithm: int,
    loss_history: List[Tuple[int, float]],
) -> None:
    """Write per-epoch loss records to biz_price_model_training_loss_curve.

    Old records for the same (model_id, algorithm) are deleted first so
    every training run is a clean replacement.
    """
    # Delete old loss records
    where = f"model_id = {model_id} AND algorithm = '{algorithm}'"
    delete_where(conn, TABLE_TRAINING_LOSS_CURVE, where)

    if not loss_history:
        return

    rows = []
    for epoch_val, loss_val in loss_history:
        rows.append({
            "model_id": model_id,
            "algorithm": str(algorithm),
            "epoch_val": epoch_val,
            "loss_val": loss_val,
            "mark": None,
            "update_at": pd.Timestamp.now(),
        })
    df = pd.DataFrame(rows)
    insert_dataframe(conn, df, TABLE_TRAINING_LOSS_CURVE)
    logger.info("Loss curve: %d rows written", len(df))


# ---------------------------------------------------------------------------
# Regroup predictions back to per-date 95-column rows
# ---------------------------------------------------------------------------

def _regroup_predictions_by_date(
    y_pred: np.ndarray,
    dates: np.ndarray,
    data_point: int = 96,
    time_slots: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Regroup flat predictions into per-date 96-column detail rows.

    When *time_slots* is provided, each prediction is written back to its
    exact source ``dataXXXX`` slot.  This is required for mixed-cadence
    models where the target index is 48-point but feature indices are
    96-point: output placement must follow the target samples, not the
    number of predictions seen so far in a day.

    If *time_slots* is omitted, the legacy sequential mapping is retained.
    """
    detail_cols = get_training_detail_columns()
    relevant_slots = set(get_relevant_data_columns(data_point))
    skipped_slots = set()

    temp_data: Dict[str, Any] = {
        "data_date": [str(d)[:10] for d in dates],
        "pred": y_pred,
    }
    if time_slots is not None:
        temp_data["time_slot"] = [str(s) for s in time_slots]
    temp = pd.DataFrame(temp_data)

    if time_slots is None:
        mapping = get_detail_column_mapping(data_point)
        temp["slot_idx"] = temp.groupby("data_date").cumcount()

    result_rows: List[Dict[str, Any]] = []
    for date_val, group in temp.groupby("data_date"):
        row: Dict[str, Any] = {"data_date": date_val}
        for _, item in group.iterrows():
            if time_slots is not None:
                col = str(item["time_slot"])
                if col not in relevant_slots or col not in detail_cols:
                    skipped_slots.add(col)
                    continue
                row[col] = item["pred"]
                continue

            slot = int(item["slot_idx"])
            if slot < len(mapping) and mapping[slot] < len(detail_cols):
                row[detail_cols[mapping[slot]]] = item["pred"]
        result_rows.append(row)

    if skipped_slots:
        logger.warning(
            "Skipped %d prediction slots outside data_point=%s detail mapping: %s",
            len(skipped_slots), data_point, sorted(skipped_slots),
        )

    result = pd.DataFrame(result_rows)
    # Ensure all 96 detail columns exist (unmapped ones stay NULL after DB write)
    for c in detail_cols:
        if c not in result.columns:
            result[c] = np.nan
    return result[["data_date"] + detail_cols]


# ---------------------------------------------------------------------------
# Step 9-10: Write training results
# ---------------------------------------------------------------------------

def _write_results(
    conn,
    model_id: int,
    algorithm: int,
    accuracy: float,
    model_path: str,
    detail_df: pd.DataFrame,
    data_point: int = 96,
) -> None:
    """Write training result (accuracy) and per-date detail to DB.

    Uses ``delete_and_insert`` for idempotent overwrite so repeated runs
    for the same (model_id, algorithm) are safe.
    """
    where = f"model_id = {model_id} AND algorithm = {algorithm}"

    # --- Training result (one row) ---
    training_df = pd.DataFrame([{
        "model_id": model_id,
        "algorithm": algorithm,
        "accuracy": accuracy,
        "run_status": "completed",
        "model_path": model_path,
    }])
    delete_and_insert(conn, training_df, TABLE_TRAINING, where)

    # --- Training detail (one row per date) ---
    # Always clean stale rows so an empty test set doesn't leave orphans.
    delete_where(conn, TABLE_TRAINING_DETAIL, where)
    if not detail_df.empty:
        detail_df = detail_df.copy()
        detail_df["model_id"] = model_id
        detail_df["algorithm"] = algorithm

        detail_cols = get_training_detail_columns()
        # Only write the relevant detail columns for this data_point
        relevant = get_relevant_data_columns(data_point)
        relevant_detail = [c for c in relevant if c in detail_df.columns]
        col_order = ["model_id", "algorithm", "data_date"] + relevant_detail
        detail_df = detail_df[[c for c in col_order if c in detail_df.columns]]
        insert_dataframe(conn, detail_df, TABLE_TRAINING_DETAIL)

    logger.info(
        "Results written: accuracy=%.6f, detail rows=%d",
        accuracy,
        len(detail_df),
    )


# ---------------------------------------------------------------------------
# Step 12: Save model
# ---------------------------------------------------------------------------

def _save_model(model, model_id: int, algorithm: int, model_dir: str) -> str:
    """Persist trained model to disk via joblib.

    Returns the absolute path of the saved file.
    """
    os.makedirs(model_dir, exist_ok=True)
    filename = f"{model_id}_{algorithm}.pkl"
    path = os.path.join(model_dir, filename)
    model.save(path)
    logger.info("Model saved to %s", path)
    return path


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_train(
    model_id: int,
    algorithm: int,
    dry_run: bool = False,
) -> Dict[str, str]:
    """Main training orchestrator.

    Parameters
    ----------
    model_id : int
        Model ID from ``biz_price_model``.
    algorithm : int
        Algorithm type code (1 = Lasso, 2 = Ridge, ...).
    dry_run : bool
        If ``True``, compute everything but skip DB writes and model save.

    Returns
    -------
    dict
        ``{"status": "success|failed", "errorMsg": "..."}``
    """
    config = get_config()
    db_params = config.get_db_connection_params()
    result: Dict[str, str] = {"status": "success", "errorMsg": ""}

    # Initialize condensed DB logger
    tlog = TrainingLogger(model_id)
    tlog.start("模型训练任务启动")

    try:
        with get_connection(db_params) as conn:
            # Step 1: Base params
            tlog.section("读取配置")
            base_params = _read_base_params(conn, model_id)
            train_ratio = float(base_params.get("train_ratio", 0.8))
            tlog.info(f"训练集比例: {train_ratio:.0%}")

            # Step 2: Model config
            model_config = _read_model_config(conn, model_id)
            target_code = model_config["target_code"]
            time_slots = model_config["time_slots"]
            tlog.info(f"目标指标: {target_code}")
            tlog.info(f"时间窗口: {len(time_slots)} 个区间")

            # Step 3: Feature list
            feature_codes_for_probe = _read_feature_list(conn, model_id, exclude_code=target_code)

            # Resolve data_point.  Training-detail output represents the
            # target index, so the target row's cadence is the only row-level
            # fallback allowed here; feature rows may be finer-grained.
            target_row_dp = _probe_target_row_data_point(conn, target_code, time_slots)
            if target_row_dp is not None and "point" in base_params:
                try:
                    configured_dp = int(base_params["point"])
                    validate_data_point(configured_dp)
                    if configured_dp != int(target_row_dp):
                        logger.warning(
                            "Configured point=%s differs from target data_point=%s "
                            "for model_id=%s; explicit config still wins",
                            configured_dp, target_row_dp, model_id,
                        )
                except (TypeError, ValueError):
                    # resolve_data_point will log the invalid configured value.
                    pass
            data_point = resolve_data_point(base_params, row_data_point=target_row_dp)
            tlog.info(f"数据点数: {data_point}")
            tlog.finish_section("读取配置")

            # Step 3: Feature list (reuse probe result)
            tlog.section("特征加载")
            feature_codes = feature_codes_for_probe
            tlog.info(f"输入特征数: {len(feature_codes)}")
            tlog.finish_section("特征加载")

            # Step 4: Load data
            tlog.section("数据加载")
            all_codes = [target_code] + feature_codes
            raw_df = _load_data(conn, all_codes, time_slots, data_point=data_point)
            tlog.info(f"加载原始数据: {len(raw_df):,} 行")
            tlog.finish_section("数据加载")

            # Step 5: Build X, y
            tlog.section("数据集构建")
            X, y, dates, sample_slots = _build_datasets(
                raw_df, target_code, feature_codes, return_time_slots=True,
            )
            tlog.info(f"样本总量: {X.shape[0]:,} 条")
            tlog.info(f"特征维度: {X.shape[1]}")
            tlog.finish_section("数据集构建")

            # Step 6: Split
            tlog.section("数据集划分")
            (
                X_train, X_test, y_train, y_test, dates_train, dates_test,
                slots_train, slots_test,
            ) = _split_dataset(X, y, dates, train_ratio, time_slots=sample_slots)
            tlog.info(f"训练集: {len(X_train):,} 条 ({len(X_train)/len(X)*100:.0f}%)")
            tlog.info(f"测试集: {len(X_test):,} 条 ({len(X_test)/len(X)*100:.0f}%)")
            tlog.finish_section("数据集划分")

            # Step 7: Create model
            algo_name = ALGORITHM_NAMES.get(algorithm, f"Algorithm-{algorithm}")

            tlog.section(algo_name)
            # Pass all base params through; each model chooses the keys it
            # understands and applies its own defaults.  This keeps the
            # trainer agnostic to algorithm-specific hyperparameters
            # (e.g. alpha for Ridge, n_estimators for LightGBM/RF,
            # train_window for Stacking).
            model_params = dict(base_params)
            # Let the HistoricalMean baseline know the cadence explicitly.
            model_params.setdefault("n_slots", data_point)
            model = _create_model(algorithm, model_params)
            tlog.info(f"初始化{algo_name}模型...")
            tlog.info(f"参数: {model_params}")

            # Step 8: Train + loss curve
            logger.info("Training model (algorithm=%d)...", algorithm)
            model.fit(X_train, y_train)
            loss_history = model.get_loss_history()

            if not dry_run:
                _write_loss_curve(conn, model_id, algorithm, loss_history)

            # Step 9: Evaluate on test set
            y_pred = model.predict(X_test)
            smape_val = selfdefine_smape(y_pred, y_test)
            accuracy = 1.0 - smape_val
            logger.info("Test smape=%.6f, accuracy=%.6f", smape_val, accuracy)

            # Accuracy is already (1 - smape); convert to percentage for log
            accuracy_pct = accuracy * 100
            tlog.finish_section(algo_name, accuracy_pct)

            detail_df = _regroup_predictions_by_date(
                y_pred, dates_test, data_point=data_point, time_slots=slots_test,
            )

            # Model save path
            model_dir = os.path.join(
                os.path.dirname(__file__), "..", "..", "model",
            )
            model_path = os.path.abspath(
                os.path.join(model_dir, f"{model_id}_{algorithm}.pkl"),
            )

            if dry_run:
                logger.info(
                    "[DRY-RUN] Training complete. accuracy=%.6f, detail=%d rows",
                    accuracy,
                    len(detail_df),
                )
                logger.info("[DRY-RUN] Would save model to %s", model_path)
                tlog.info("[DRY-RUN] 训练完成，跳过写入")
                return result

            # Step 10: Write results
            _write_results(conn, model_id, algorithm, accuracy, model_path, detail_df, data_point=data_point)

            # Step 11: Re-train on all data
            tlog.section("全量重训")
            logger.info("Re-training on all data (%d samples)...", len(X))
            model.fit(X, y)
            tlog.info(f"全量数据训练完成: {len(X):,} 条")

            # Step 12: Save model
            _save_model(model, model_id, algorithm, model_dir)
            tlog.finish_section("全量重训")

            logger.info(
                "Training complete for model_id=%s, algorithm=%d",
                model_id,
                algorithm,
            )

    except Exception as e:
        logger.exception(
            "Training failed for model_id=%s, algorithm=%d",
            model_id,
            algorithm,
        )
        tlog.info(f"[错误] {str(e)}")
        try:
            tlog.finish(db_params)
        except Exception:
            logger.warning("Failed to write training log to DB")
        result = {"status": "failed", "errorMsg": str(e)}

    # Write condensed log to DB on success (outside try/except so a log
    # write failure does NOT flip a successful training to "failed").
    if result["status"] == "success":
        try:
            tlog.finish(db_params)
        except Exception:
            logger.warning(
                "Training log write failed (training result unaffected)"
            )

    return result
