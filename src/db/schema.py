"""
Schema resolver for multi-tenant database isolation.

Provides formatting utilities that turn short table names into
fully-qualified "schema.table" strings using a schema-mapping dict.
"""

from typing import Dict, List, Optional


SCHEMA = "psts_zj_new"

TABLE_MODEL = f"{SCHEMA}.biz_price_model"
TABLE_SRC_ALL_INDEX = f"{SCHEMA}.biz_price_model_src_all_index"
TABLE_SRC_INDEX = f"{SCHEMA}.biz_price_model_src_index"
TABLE_ORIGINAL = f"{SCHEMA}.biz_price_model_original_data"
# Legacy clean tables — no longer written/read by cleaner/trainer/predictor.
# Cleaning results are now upserted back into TABLE_ORIGINAL with source=1.
# Kept for any external/historical callers still importing these names.
TABLE_CLEAN = f"{SCHEMA}.biz_arithmetic_relevance_original_data_clean"
TABLE_CLEAN_RECORD = f"{SCHEMA}.biz_arithmetic_relevance_original_data_clean_record"
TABLE_ANALYSIS_COEF = f"{SCHEMA}.biz_price_model_analysis_coef"

# --- Training / modelling tables ---
TABLE_TRAINING = f"{SCHEMA}.biz_price_model_training"
TABLE_TRAINING_DETAIL = f"{SCHEMA}.biz_price_model_training_detail"
TABLE_TRAINING_LOSS_CURVE = f"{SCHEMA}.biz_price_model_training_loss_curve"
TABLE_TRAINING_ARITHMETIC_BASE = f"{SCHEMA}.biz_price_model_training_arithmetic_base"
TABLE_TRAINING_LOG = f"{SCHEMA}.biz_price_model_training_log"
TABLE_PREDICT_DETAIL = f"{SCHEMA}.biz_price_model_predict_detail"
# Daily boundary-correction detail (one row per (model_id, data_date, correction_type, index_code))
TABLE_PREDICT_DAILY_DETAIL = f"{SCHEMA}.biz_price_model_predict_daily_detail"
# Long-term prediction tables
TABLE_PREDICT_LONG_DETAIL = f"{SCHEMA}.biz_price_model_predict_long_detail"
TABLE_PREDICT_DAILY_LONG_DETAIL = f"{SCHEMA}.biz_price_model_predict_daily_long_detail"


def build_time_condition(time_slots: List[Dict[str, str]]) -> str:
    """根据 time_slots 多段日期拼凑 SQL 时间条件。

    示例输出:
      (data_date >= '2026-06-01' AND data_date <= '2026-06-15')
      OR (data_date >= '2026-06-16' AND data_date <= '2026-06-30')
    """
    parts = []
    for slot in time_slots:
        sd = slot.get("startDate", "")
        ed = slot.get("endDate", "")
        if sd and ed:
            parts.append(f"(data_date >= '{sd}' AND data_date <= '{ed}')")
    return " OR ".join(parts) if parts else "1=0"


def resolve_schema(
    tables_schema: Dict[str, str],
    short_name: str,
) -> str:
    """Return the schema name for a short table name.

    Args:
        tables_schema: Dict mapping short table names to schema names.
        short_name: The short (unqualified) table name to look up.

    Returns:
        The schema name for *short_name*.

    Raises:
        KeyError: If *short_name* is not present in *tables_schema*.
    """
    return tables_schema[short_name]


def touch_schema(
    tables_schema: Dict[str, str],
    table_name: str,
) -> str:
    """Return the fully-qualified ``schema.table`` name.

    Args:
        tables_schema: Dict mapping short table names to schema names.
        table_name: The short (unqualified) table name to look up.

    Returns:
        The ``schema.table`` string.

    Raises:
        KeyError: If *table_name* is not present in *tables_schema*.
    """
    return f"{tables_schema[table_name]}.{table_name}"


def get_table_name(
    tables_schema: Dict[str, str],
    table_name: str,
    suffix: str = "base",
) -> str:
    """Return the fully-qualified ``schema.table`` name.

    Behaves identically to :func:`touch_schema`.  The *suffix* parameter
    is accepted for API compatibility with callers that distinguish
    multiple variants of the same logical table, but the current
    implementation ignores it.

    Args:
        tables_schema: Dict mapping short table names to schema names.
        table_name: The short (unqualified) table name to look up.
        suffix: Ignored; reserved for future use (default ``"base"``).

    Returns:
        The ``schema.table`` string.

    Raises:
        KeyError: If *table_name* is not present in *tables_schema*.
    """
    return f"{tables_schema[table_name]}.{table_name}"
