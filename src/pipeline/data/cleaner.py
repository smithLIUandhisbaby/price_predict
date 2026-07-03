# -*- coding: utf-8 -*-
"""
数据清洗模块 — 前向填充缺失值并将结果写回源值表 (source=1)

流程:
  1. 从 biz_price_model 读取 time_slots (真实时间范围)
  2. 从 biz_price_model_src_index 读取模型关联的输入特征 (index_code)
  3. 从 biz_price_model_original_data 拉取 ``source IS NULL`` 的原始数据
  4. 执行前向填充清洗
  5. 把清洗后的整行 UPSERT 回 biz_price_model_original_data，source=1
     - 先删除当前 (index_code, data_date) 范围内 source=1 的旧记录
     - 再批量插入 ffill 后的整行 (data_label=0)
  6. 回写模型状态 clean_type_result

返回: {"status":"success|failed","errorMsg":"成功为空|失败原因"}

注：旧的 ``..._clean`` / ``..._clean_record`` 双表方案已废弃；
所有训练/预测/相关性 SQL 都直接读源表并按
``source NULLS FIRST`` 取“真实值优先，缺失再用人工清洗”。
"""

import json
from typing import Dict, List

import pandas as pd
import numpy as np

from src.common.config import get_config
from src.common.logging import get_logger
from src.common.kit import parse_time_slots
from src.db.connection import get_connection
from src.db.data_rules import get_all_columns
from src.db.schema import (
    TABLE_MODEL, TABLE_SRC_INDEX, TABLE_ORIGINAL,
    build_time_condition,
)

logger = get_logger("cleaner")


def _build_fetch_sql(index_codes: List[str], time_slots: List[Dict[str, str]]) -> str:
    """构建从源表拉取 ``source IS NULL`` (真实值) 行的 SQL。"""
    codes_sql = ",".join(f"'{c}'" for c in index_codes)
    time_cond = build_time_condition(time_slots)
    return f"""
        SELECT id, index_code, data_date, data_point,
               {",".join(get_all_columns())},
               source, data_label
        FROM {TABLE_ORIGINAL}
        WHERE index_code IN ({codes_sql})
          AND ({time_cond})
          AND source IS NULL
        ORDER BY index_code, data_date
    """


def _clean_forward_fill(row: pd.Series, data_cols: List[str]) -> pd.Series:
    """对单行数据执行前向填充 (ffill)，仅修改实际缺失的单元格。

    - 已有值的单元格保持原始字符串不变
    - 缺失位置用同行前一个非空值填充，转为 str
    - 行首连续 NaN 保持原样 (None)
    """
    original = row[data_cols]
    numeric_vals = pd.to_numeric(original, errors="coerce")
    was_missing = numeric_vals.isna()
    filled_numeric = numeric_vals.ffill()
    result = original.copy()
    still_nan = filled_numeric.isna()
    fill_mask = was_missing & ~still_nan
    result[fill_mask] = filled_numeric[fill_mask].astype(str)
    return result


def _count_bfill_needed(row: pd.Series, data_cols: List[str]) -> int:
    """统计行首连续 NaN 数量 (即需要 bfill 才能填满的位置)。"""
    numeric_vals = pd.to_numeric(row[data_cols], errors="coerce")
    count = 0
    for v in numeric_vals:
        if pd.isna(v):
            count += 1
        else:
            break
    return count


def run_clean(model_id: int, dry_run: bool = False) -> Dict[str, str]:
    """执行数据清洗主流程：ffill 真实值行，再以 ``source=1`` 写回源表。"""
    config = get_config()
    db_params = config.get_db_connection_params()
    result = {"status": "success", "errorMsg": ""}

    try:
        with get_connection(db_params) as conn:
            logger.info("读取模型配置 model_id=%s", model_id)
            model_sql = f"""
                SELECT id, name, target_index_code, time_slots
                FROM {TABLE_MODEL}
                WHERE id = {model_id}
            """
            model_df = pd.read_sql_query(model_sql, conn)
            if model_df.empty:
                return {"status": "failed", "errorMsg": f"模型 {model_id} 不存在"}

            model_row = model_df.iloc[0]
            time_slots = parse_time_slots(model_row["time_slots"])
            target_index_code = model_row["target_index_code"]

            if not time_slots:
                return {"status": "failed", "errorMsg": "模型 time_slots 为空，无法确定时间范围"}

            logger.info("模型 %s: time_slots=%d 段, target=%s",
                        model_id, len(time_slots), target_index_code)

            index_sql = f"""
                SELECT id, index_code, day_offset, quarter_offset
                FROM {TABLE_SRC_INDEX}
                WHERE model_id = {model_id}
            """
            index_df = pd.read_sql_query(index_sql, conn)
            if index_df.empty:
                return {"status": "failed", "errorMsg": "模型无关联特征 (biz_price_model_src_index)"}

            all_index_codes = index_df["index_code"].unique().tolist()
            logger.info("待清洗指标: %d 个 (含目标指标 %s)", len(all_index_codes), target_index_code)

            fetch_sql = _build_fetch_sql(all_index_codes, time_slots)
            raw_df = pd.read_sql_query(fetch_sql, conn)
            if raw_df.empty:
                return {"status": "failed", "errorMsg": "原始数据为空 (source IS NULL)"}

            logger.info("拉取真实值行: %d 行", len(raw_df))

            data_cols = get_all_columns()
            existing_data_cols = [c for c in data_cols if c in raw_df.columns]

            # 统计清洗影响 + 构造写回行
            integrity_rows = 0
            cleaned_rows: List[Dict] = []

            for _, row in raw_df.iterrows():
                numeric_vals = pd.to_numeric(row[existing_data_cols], errors="coerce")
                was_missing = numeric_vals.isna()
                filled_numeric = numeric_vals.ffill()
                still_nan = filled_numeric.isna()
                fill_mask = was_missing & ~still_nan
                if fill_mask.any():
                    integrity_rows += 1

                # 构造完整的源表行: index_code, data_date, data_point, 96 列, source=1
                new_row: Dict = {
                    "index_code": row["index_code"],
                    "data_date": row["data_date"],
                    "data_point": row["data_point"],
                }
                filled = row[existing_data_cols].copy()
                filled[fill_mask] = filled_numeric[fill_mask].astype(str)
                for c in existing_data_cols:
                    v = filled[c]
                    new_row[c] = v if not pd.isna(v) else None
                new_row["source"] = 1
                new_row["data_label"] = 0
                new_row["update_at"] = pd.Timestamp.now()
                cleaned_rows.append(new_row)

            cleaned_df = pd.DataFrame(cleaned_rows)

            if dry_run:
                logger.info(
                    "[DRY-RUN] 将写入 %d 行 source=1 清洗数据 (其中 %d 行实际触发 ffill)",
                    len(cleaned_df), integrity_rows,
                )
                return result

            logger.info("写入清洗数据 (source=1) %d 行", len(cleaned_df))
            cursor = conn.cursor()
            try:
                time_cond = build_time_condition(time_slots)
                codes_in = ",".join(f"'{c}'" for c in all_index_codes)

                # 幂等性: 先删 (index_code, time_slots, source=1) 范围内旧记录
                del_sql = f"""
                    DELETE FROM {TABLE_ORIGINAL}
                    WHERE index_code IN ({codes_in})
                      AND ({time_cond})
                      AND source = 1
                """
                cursor.execute(del_sql)
                deleted = cursor.rowcount
                logger.info("删除旧清洗记录 (source=1) %d 行", deleted)

                if not cleaned_df.empty:
                    from psycopg2.extras import execute_values
                    tuples = [tuple(x) for x in cleaned_df.to_numpy()]
                    cols = ",".join(list(cleaned_df.columns))
                    insert_sql = (
                        f"INSERT INTO {TABLE_ORIGINAL}({cols}) VALUES %s"
                    )
                    execute_values(cursor, insert_sql, tuples)

                clean_type_result = [
                    {
                        "title": "指标值完整性",
                        "value": f"{integrity_rows} 条",
                        "status": "finish",
                    },
                    {
                        "title": "零值清洗",
                        "value": "0 条",
                        "status": "finish",
                    },
                ]
                update_sql = f"""
                    UPDATE {TABLE_MODEL}
                    SET clean_type_result = %s::jsonb,
                        clean_type = '1',
                        update_at = NOW()
                    WHERE id = %s
                """
                cursor.execute(
                    update_sql,
                    (json.dumps(clean_type_result, ensure_ascii=False), model_id),
                )

                conn.commit()
                logger.info("数据清洗完成 model_id=%s", model_id)

            except Exception:
                conn.rollback()
                raise

    except Exception as e:
        logger.exception("数据清洗失败 model_id=%s", model_id)
        result = {"status": "failed", "errorMsg": str(e)}

    return result
