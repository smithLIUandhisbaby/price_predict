# -*- coding: utf-8 -*-
"""
Pearson 相关系数分析模块

流程:
  1. 从 biz_price_model 读取 time_slots + target_index_code
  2. 从 biz_price_model_src_index 读取模型关联的输入特征 (index_code)
  3. 从 biz_arithmetic_relevance_original_data_clean 读取清洗后数据
  4. 对每个特征，同一天的 96 点与目标指标做 Pearson 相关
  5. 结果写入 psts_zj_new.biz_price_model_analysis_coef

返回: {"status":"success|failed","errorMsg":"成功为空|失败原因"}
"""

import json
import sys
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
from scipy import stats

from src.common.config import get_config
from src.common.logging import get_logger
from src.common.kit import parse_time_slots
from src.db.connection import get_connection
from src.db.data_rules import (
    get_all_columns,
    get_relevant_data_columns,
    resolve_data_point,
)
from src.db.schema import (
    TABLE_MODEL, TABLE_SRC_INDEX, TABLE_ORIGINAL,
    TABLE_ANALYSIS_COEF, TABLE_TRAINING_ARITHMETIC_BASE,
    build_time_condition,
)

logger = get_logger("correlation")


def _build_query_sql(
    index_code: str, time_slots: List[Dict[str, str]],
    data_point: int = 96,
) -> str:
    """构建指标数据查询 SQL。

    根据 *data_point* 只选取有效列（48 点 → data0030..data2400，96 点 → data0015..data2400）。

    source 优先级: 每个 (index_code, data_date) 优先取 ``source IS NULL``
    (真实值)，缺失日期再回退到 ``source = 1`` (人工清洗值)。
    通过 ``DISTINCT ON + ORDER BY source NULLS FIRST`` 实现。
    """
    data_cols = get_relevant_data_columns(data_point)
    cols_str = ",".join(data_cols)
    time_cond = build_time_condition(time_slots)
    return f"""
        SELECT DISTINCT ON (data_date) data_date, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code = '{index_code}'
          AND ({time_cond})
          AND (source IS NULL OR source = 1)
        ORDER BY data_date, source NULLS FIRST
    """


def _align_and_flatten(
    target_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    data_point: int = 96,
) -> Tuple[np.ndarray, np.ndarray]:
    """将目标和特征数据按日期对齐，展平为一维数组计算 Pearson。

    只使用与 *data_point* 相关的列。
    """
    merged = pd.merge(
        target_df[["data_date"]].assign(target_idx=range(len(target_df))),
        feature_df[["data_date"]].assign(feature_idx=range(len(feature_df))),
        on="data_date",
        how="inner",
    )
    if merged.empty:
        return np.array([]), np.array([])

    relevant = get_relevant_data_columns(data_point)
    target_data_cols = [c for c in relevant if c in target_df.columns]
    feature_data_cols = [c for c in relevant if c in feature_df.columns]

    target_vals = []
    feature_vals = []

    for _, row in merged.iterrows():
        t_row = target_df.iloc[row["target_idx"]]
        f_row = feature_df.iloc[row["feature_idx"]]

        t_series = pd.to_numeric(t_row[target_data_cols], errors="coerce")
        f_series = pd.to_numeric(f_row[feature_data_cols], errors="coerce")

        aligned = pd.DataFrame({"t": t_series, "f": f_series}).dropna()
        target_vals.extend(aligned["t"].values)
        feature_vals.extend(aligned["f"].values)

    return np.array(target_vals), np.array(feature_vals)


def _build_panel(
    index_dfs: Dict[int, pd.DataFrame],
    data_point: int = 96,
) -> pd.DataFrame:
    """Stack per-index wide frames into a long panel suitable for n×n corr.

    Each input frame in *index_dfs* has the shape ``(n_days, 1 + n_slots)``
    with columns ``data_date, data0015..data2400`` (or the subset relevant
    for *data_point*).  The returned panel has one row per
    ``(data_date, time_slot)`` and one column per ``src_index_id``.
    ``pandas.DataFrame.corr`` then pairs columns and handles NaN per pair.
    """
    relevant = set(get_relevant_data_columns(data_point))
    series_by_id: Dict[int, pd.Series] = {}
    for src_id, df in index_dfs.items():
        if df.empty:
            continue
        data_cols = [c for c in df.columns if c in relevant]
        if not data_cols:
            continue
        long_df = df.melt(
            id_vars=["data_date"],
            value_vars=data_cols,
            var_name="time_slot",
            value_name="value",
        )
        long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
        series_by_id[src_id] = long_df.set_index(
            ["data_date", "time_slot"]
        )["value"].rename(src_id)
    if not series_by_id:
        return pd.DataFrame()
    return pd.concat(series_by_id.values(), axis=1)


def run_analysis(model_id: int, dry_run: bool = False) -> Dict[str, str]:
    """执行 Pearson 相关系数分析。"""
    config = get_config()
    db_params = config.get_db_connection_params()
    result = {"status": "success", "errorMsg": ""}

    try:
        with get_connection(db_params) as conn:
            logger.info("读取模型配置 model_id=%s", model_id)
            model_sql = f"""
                SELECT id, target_index_code, time_slots
                FROM {TABLE_MODEL}
                WHERE id = {model_id}
            """
            model_df = pd.read_sql_query(model_sql, conn)
            if model_df.empty:
                return {"status": "failed", "errorMsg": f"模型 {model_id} 不存在"}

            model_row = model_df.iloc[0]
            target_index_code = model_row["target_index_code"]
            time_slots = parse_time_slots(model_row["time_slots"])

            # Read data_point from base params
            base_sql = f"""
                SELECT para_name, para_value
                FROM {TABLE_TRAINING_ARITHMETIC_BASE}
                WHERE model_id = {model_id}
            """
            base_df = pd.read_sql_query(base_sql, conn)
            base_params: Dict[str, str] = {}
            for _, row in base_df.iterrows():
                base_params[row["para_name"]] = row["para_value"]

            if not target_index_code:
                return {"status": "failed", "errorMsg": "模型 target_index_code 为空"}
            if not time_slots:
                return {"status": "failed", "errorMsg": "模型 time_slots 为空，无法确定时间范围"}

            # Resolve data_point — L1 base_params → L2 row.data_point → L3 default(96)
            row_dp = None
            need_probe = (
                "point" not in base_params
                or not str(base_params.get("point", "")).strip().isdigit()
            )
            if need_probe:
                time_cond = build_time_condition(time_slots)
                probe_sql = f"""
                    SELECT data_point
                    FROM {TABLE_ORIGINAL}
                    WHERE index_code = '{target_index_code}'
                      AND ({time_cond})
                    ORDER BY data_date DESC
                    LIMIT 1
                """
                probe_df = pd.read_sql_query(probe_sql, conn)
                if not probe_df.empty:
                    row_dp = probe_df.iloc[0]["data_point"]
            data_point = resolve_data_point(base_params, row_data_point=row_dp)
            logger.info("Pearson 分析 data_point=%d", data_point)

            logger.info("目标指标: %s, time_slots=%d 段", target_index_code, len(time_slots))

            index_sql = f"""
                SELECT id, index_code
                FROM {TABLE_SRC_INDEX}
                WHERE model_id = {model_id}
                  AND actual_selected = true
            """
            index_df = pd.read_sql_query(index_sql, conn)
            if index_df.empty:
                return {"status": "failed", "errorMsg": "模型无关联特征 (biz_price_model_src_index)"}

            feature_list = index_df.to_dict("records")
            logger.info("特征数量: %d", len(feature_list))

            # n×n correlation: load every index in src_index once, build a
            # panel keyed by (data_date, time_slot) with one column per
            # src_index_id, then call DataFrame.corr.  pandas handles NaN
            # pairwise (min_periods=2 keeps very-sparse pairs out).
            index_dfs: Dict[int, pd.DataFrame] = {}
            id_to_code: Dict[int, str] = {}
            for feat in feature_list:
                feat_code = feat["index_code"]
                src_id = int(feat["id"])
                id_to_code[src_id] = feat_code
                sql = _build_query_sql(feat_code, time_slots, data_point=data_point)
                df = pd.read_sql_query(sql, conn)
                if df.empty:
                    logger.warning("特征 %s (src_index_id=%d) 无数据", feat_code, src_id)
                index_dfs[src_id] = df
                logger.info("加载特征 %s: %d 行", feat_code, len(df))

            panel = _build_panel(index_dfs, data_point=data_point)
            if panel.empty or panel.shape[1] < 2:
                return {
                    "status": "failed",
                    "errorMsg": "可用特征数据不足以计算 n×n 相关性（至少需要 2 列非空）",
                }

            # min_periods=2 → NaN cell for pairs with fewer than 2 common
            # observations.  We persist all n² entries (including the
            # diagonal r=1.0) — easier for the FE to render than a half-matrix.
            corr_mat = panel.corr(method="pearson", min_periods=2)
            logger.info("Pearson 相关矩阵: %dx%d", corr_mat.shape[0], corr_mat.shape[1])

            coef_results: List[Dict] = []
            # Outer index = "this is the row's metric (src_index_id)";
            # inner = "correlated against this other metric (target_src_index_id)".
            for src_id in corr_mat.index:
                for other_id in corr_mat.columns:
                    r = corr_mat.loc[src_id, other_id]
                    if pd.isna(r):
                        accuracy = 0.0
                    else:
                        accuracy = round(float(r), 6)
                    coef_results.append({
                        "model_id": model_id,
                        "src_index_id": int(src_id),
                        "target_src_index_id": int(other_id),
                        "accuracy": accuracy,
                        "org_id": None,
                    })

            coef_df = pd.DataFrame(coef_results)

            if dry_run:
                logger.info("[DRY-RUN] 计算完成，共 %d 个特征系数", len(coef_df))
                logger.info("[DRY-RUN] 系数明细:\n%s", coef_df.to_string(index=False))
                return result

            logger.info("写入分析系数 %d 条", len(coef_df))
            cursor = conn.cursor()
            try:
                del_sql = f"""
                    DELETE FROM {TABLE_ANALYSIS_COEF}
                    WHERE model_id = {model_id}
                """
                cursor.execute(del_sql)
                deleted = cursor.rowcount
                logger.info("删除旧分析系数 %d 条", deleted)

                if not coef_df.empty:
                    from psycopg2.extras import execute_values
                    tuples = [tuple(x) for x in coef_df.to_numpy()]
                    cols = ",".join(list(coef_df.columns))
                    insert_sql = f"INSERT INTO {TABLE_ANALYSIS_COEF}({cols}) VALUES %s"
                    execute_values(cursor, insert_sql, tuples)

                conn.commit()
                logger.info("Pearson 系数分析完成 model_id=%s", model_id)

            except Exception as e:
                conn.rollback()
                raise

    except Exception as e:
        logger.exception("数据分析失败 model_id=%s", model_id)
        result = {"status": "failed", "errorMsg": str(e)}

    return result
