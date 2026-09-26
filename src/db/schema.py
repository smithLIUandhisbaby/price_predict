"""
Schema resolver for multi-tenant database isolation.

Provides formatting utilities that turn short table names into
fully-qualified "schema.table" strings using a schema-mapping dict.
"""

from typing import Dict, List

from src.common.config import get_config


def _current_schema() -> str:
    """Resolve the active DB schema from config (no hardcoded province)."""
    return get_config().get_db_schema()


SCHEMA = _current_schema()

TABLE_MODEL = f"{SCHEMA}.biz_price_model"
TABLE_SRC_INDEX = f"{SCHEMA}.biz_price_model_src_index"
TABLE_ORIGINAL = f"{SCHEMA}.biz_price_model_original_data"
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
