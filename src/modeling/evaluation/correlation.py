# -*- coding: utf-8 -*-
"""
Pearson 相关系数分析模块

参考 V3 CorrelationAnalysis.py 的 data_process() 方法，构建包含以下特征的矩阵：
  1. 原始指标值（target + features）
  2. 时间特征（timesequence）—— 时刻序号、星期、节假日

每行 = 一个时间点（一天 × 一个时刻），每列 = 一个特征。
dropna 后计算 Pearson 相关矩阵，结果写入 biz_price_model_analysis_coef。

返回: {"status":"success|failed","errorMsg":"成功为空|失败原因"}
"""

from typing import Dict, List
from datetime import date, timedelta

import pandas as pd

from src.common.config import get_config
from src.common.logging import get_logger
from src.common.kit import parse_time_slots
from src.db.connection import get_connection
from src.db.data_rules import (
    get_relevant_data_columns,
    resolve_data_point,
)
from src.db.schema import (
    TABLE_MODEL, TABLE_SRC_INDEX, TABLE_ORIGINAL,
    TABLE_ANALYSIS_COEF, TABLE_TRAINING_ARITHMETIC_BASE,
    build_time_condition,
)
from src.pipeline.features.correlation_features import build_feature_matrix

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


def _generate_datalist(time_slots: List[Dict[str, str]]) -> List[date]:
    """根据 time_slots 生成完整的日期列表。"""
    dates = []
    for slot in time_slots:
        start = date.fromisoformat(slot["startDate"])
        end = date.fromisoformat(slot["endDate"])
        current = start
        while current <= end:
            dates.append(current)
            current += timedelta(days=1)
    return dates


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

            # 读取 src_index 配置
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

            # 加载每个指标的原始数据
            index_dfs: Dict[int, pd.DataFrame] = {}
            target_src_id = None
            for feat in feature_list:
                feat_code = feat["index_code"]
                src_id = int(feat["id"])
                if feat_code == target_index_code:
                    target_src_id = src_id
                sql = _build_query_sql(feat_code, time_slots, data_point=data_point)
                df = pd.read_sql_query(sql, conn)
                if df.empty:
                    logger.warning("特征 %s (src_index_id=%d) 无数据", feat_code, src_id)
                index_dfs[src_id] = df
                logger.info("加载特征 %s: %d 行", feat_code, len(df))

            if target_src_id is None:
                return {"status": "failed", "errorMsg": "目标指标不在 src_index 中"}

            # 生成日期列表
            datalist = _generate_datalist(time_slots)
            logger.info("日期列表: %d 天", len(datalist))

            # 构建特征矩阵（含时间特征）
            feature_matrix = build_feature_matrix(
                index_dfs=index_dfs,
                datalist=datalist,
                data_point=data_point,
            )

            if feature_matrix.empty or feature_matrix.shape[1] < 2:
                return {
                    "status": "failed",
                    "errorMsg": "可用特征数据不足以计算 n×n 相关性（至少需要 2 列非空）",
                }

            logger.info("特征矩阵: %dx%d (rows x features)", feature_matrix.shape[0], feature_matrix.shape[1])

            # 只保留原始指标列（src_index_id 列）计算 n×n 相关矩阵
            # 时间特征（quarter / week / holiday）用于丰富特征空间，但不参与最终存储
            original_cols = [c for c in feature_matrix.columns if isinstance(c, int)]
            if len(original_cols) < 2:
                return {
                    "status": "failed",
                    "errorMsg": "原始指标不足 2 个，无法计算相关性",
                }

            corr_subset = feature_matrix[original_cols]
            corr_mat = corr_subset.corr(method="pearson", min_periods=2)
            logger.info("Pearson 相关矩阵: %dx%d", corr_mat.shape[0], corr_mat.shape[1])

            coef_results: List[Dict] = []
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
                # 打印带名称的系数明细
                name_map = {int(feat["id"]): feat["index_code"] for feat in feature_list}
                display_df = coef_df.copy()
                display_df["src_name"] = display_df["src_index_id"].map(name_map)
                display_df["target_name"] = display_df["target_src_index_id"].map(name_map)
                logger.info("[DRY-RUN] 系数明细:\n%s", display_df.to_string(index=False))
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
