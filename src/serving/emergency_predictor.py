# -*- coding: utf-8 -*-
"""应急纯保序预测编排 — ``emergency_short_only`` 开启时的 -1 生产槽位。

docs/应急版本.md：预测入口只输出保序回归结果——用预测日前
``EMERGENCY_FIT_DAYS``（3）天的 (short_feature, 日前电价) 点对池化拟合
（仅剔 NaN，无质量门槛），X 仍为 ``[long_short_fusion] short_feature``
（浙江竞价空间）。置信区间 = 近 2K 天样本外逐日回放残差分位
（复用 ``residual_interval`` 与 ``interval_quantiles``）。type='day'
实时目标（docs/实时电价预测修改.md）的池化窗口结束于 D-2（[D-4, D-2]）。

LGBM 兜底链（用户确认的优先级）：

* correction_type=1 保序失效 → 运行时 LGBM（每日重训长腿）→
  离线算法 4（``model/{model_id}_4.pkl``）；
* correction_type=2/3 修正触发 → 离线算法 4（唯一真正消费修正后
  特征的路径）→ 运行时 LGBM（修正不生效，WARNING）。

所有路径统一以 ``algorithm=-1`` 落库（-1 为生产结果槽位，前端按其
取数，与内部实际产出模型无关）；实际产出路径通过日志区分。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Optional

import numpy as np

from src.common.config import get_config
from src.common.logging import get_logger
from src.db.connection import get_connection
from src.db.data_rules import get_relevant_data_columns, resolve_data_point
from src.modeling.ensemble.long_short_fusion import (
    residual_interval,
    validate_fusion_settings,
)
from src.modeling.ensemble.runtime_long_model import (
    add_lag_features,
    curves_to_long_df,
    runtime_long_predict,
)
from src.modeling.ensemble.runtime_short_model import (
    EMERGENCY_FIT_DAYS,
    emergency_replay_residuals,
    fit_short_pooled_window,
    is_curve_complete,
    short_dataset_end_offset,
)
from src.serving.common import (
    load_base_params,
    load_model_config,
    probe_predict_row_data_point,
)
from src.serving.fusion_predictor import (
    _build_curve_index,
    _history_start,
    _load_window_data,
)
from src.serving.predictor import (
    _predict_with_offline_model,
    _write_predict_interval_result,
    _write_predict_result,
)

logger = get_logger("emergency_predictor")

#: 落库槽位：-1 = 生产结果契约（前端按其取数）。
EMERGENCY_ALGORITHM = -1
#: 离线 LightGBM 兜底算法编号。
FALLBACK_OFFLINE_ALGORITHM = 4

_DATE_FMT = "%Y-%m-%d"


def _parse_date(day: str):
    return datetime.strptime(day, _DATE_FMT).date()


# ---------------------------------------------------------------------------
# LGBM fallback legs
# ---------------------------------------------------------------------------


def _runtime_lgbm_leg(
    conn,
    model_id: int,
    model_config: Dict[str, Any],
    target_code: str,
    short_feature: str,
    predict_date: str,
    data_point: int,
    data_type: int,
    dry_run: bool,
) -> bool:
    """运行时 LGBM 兜底：成功（或 dry-run 探测通过）返回 True。

    复用融合长期腿（``[历史起点, D_p]`` 曲线 → lag 长表 → 现场重训
    LGBM），输出以 ``algorithm=-1`` 点预测落库。
    """
    try:
        n_points = len(get_relevant_data_columns(data_point))
        history_start = _history_start(model_config["time_slots"])
        window_df = _load_window_data(
            conn, [target_code, short_feature],
            history_start, predict_date, data_point=data_point,
        )
        curves = _build_curve_index(window_df, data_point)
        all_days = sorted({day for (_, day) in curves})
        long_df = add_lag_features(
            curves_to_long_df(
                curves, target_code, short_feature, all_days, n_points,
            ),
            n_points,
        )
        y_long = runtime_long_predict(long_df, predict_date, n_points)
    except Exception as e:
        logger.warning("运行时 LGBM 兜底异常: %s", e)
        return False
    if y_long is None:
        logger.warning(
            "运行时 LGBM 不可用（历史不足或 %s 曲线不满 %d 点）",
            short_feature, len(get_relevant_data_columns(data_point)),
        )
        return False
    logger.info("运行时 LGBM 兜底输出: %d 点", len(y_long))
    if dry_run:
        logger.info(
            "[DRY-RUN] 运行时 LGBM 兜底 %s: %d 点，将写入预测结果 "
            "(algorithm=%d, data_type=%d, confidence_type=1)",
            predict_date, len(y_long), EMERGENCY_ALGORITHM, data_type,
        )
        return True
    _write_predict_result(
        conn, model_id, EMERGENCY_ALGORITHM, predict_date, y_long,
        data_point=data_point, data_type=data_type,
    )
    return True


def _offline_lgbm_leg(
    model_id: int,
    predict_date: str,
    correction_type: int,
    dry_run: bool,
) -> bool:
    """离线算法 4 兜底：成功返回 True，失败（pkl 缺失/X 非法）返回 False。

    走完整离线预测流程（含 2/3 修正读路径与 dayPrev 降级规则），
    结果以 ``algorithm=-1`` 落库。
    """
    try:
        _predict_with_offline_model(
            model_id, FALLBACK_OFFLINE_ALGORITHM, predict_date,
            correction_type=correction_type, dry_run=dry_run,
            write_algorithm=EMERGENCY_ALGORITHM,
        )
        logger.info(
            "离线 LightGBM(算法 %d) 兜底输出 (algorithm=%d 落库)",
            FALLBACK_OFFLINE_ALGORITHM, EMERGENCY_ALGORITHM,
        )
        return True
    except Exception as e:
        logger.warning(
            "离线 LightGBM(算法 %d) 兜底失败: %s "
            "(需 model/%s_%d.pkl，请先执行 train.py --algorithm %d)",
            FALLBACK_OFFLINE_ALGORITHM, e, model_id,
            FALLBACK_OFFLINE_ALGORITHM, FALLBACK_OFFLINE_ALGORITHM,
        )
        return False


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_emergency_short_predict(
    model_id: int,
    predict_date: str,
    correction_type: int = 1,
    dry_run: bool = False,
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Emergency pure-isotonic prediction for one D+1 day (slot -1).

    Parameters
    ----------
    model_id, predict_date, correction_type, dry_run
        Same contract as :func:`src.serving.predictor.run_predict`
        (correction_type already validated by the caller).
    settings
        Validated ``[long_short_fusion]`` settings; loaded from config
        when omitted.
    """
    config = get_config()
    result: Dict[str, str] = {"status": "success", "errorMsg": ""}
    if settings is None:
        try:
            settings = validate_fusion_settings(
                config.get_long_short_fusion_settings()
            )
        except ValueError as e:
            return {"status": "failed", "errorMsg": str(e)}

    db_params = config.get_db_connection_params()

    try:
        with get_connection(db_params) as conn:
            base_params = load_base_params(conn, model_id)
            model_config = load_model_config(conn, model_id)
            target_code = model_config["target_code"]
            short_feature = settings["short_feature"]
            codes = list(dict.fromkeys([target_code, short_feature]))

            row_dp = None
            need_probe = (
                not base_params
                or "point" not in base_params
                or not str(base_params.get("point", "")).strip().isdigit()
            )
            if need_probe:
                row_dp = probe_predict_row_data_point(
                    conn, codes, predict_date,
                )
            data_point = resolve_data_point(base_params, row_data_point=row_dp)

            if correction_type != 1:
                return _predict_via_correction_fallback(
                    conn, model_id, model_config, target_code, short_feature,
                    predict_date, data_point, correction_type, dry_run,
                )

            # ---- 主路径：纯保序（前三天池化拟合） ----
            model_type = model_config["type"]
            end_offset = short_dataset_end_offset(model_type)
            k = int(settings.get("error_window_days", 5))
            n_replay = 2 * k
            window_start = (
                _parse_date(predict_date)
                - timedelta(
                    days=n_replay + EMERGENCY_FIT_DAYS + end_offset - 1
                )
            ).strftime(_DATE_FMT)
            window_df = _load_window_data(
                conn, codes, window_start, predict_date, data_point=data_point,
            )
            curves = _build_curve_index(window_df, data_point)

            x_pred = curves.get((short_feature, predict_date))
            short_model, used_days, n_pairs, note = fit_short_pooled_window(
                curves, target_code, short_feature, predict_date,
                EMERGENCY_FIT_DAYS, settings, model_type=model_type,
            )
            iso_failed_reason: Optional[str] = None
            if short_model is None:
                iso_failed_reason = (
                    f"截止 D-{end_offset} 的前 {EMERGENCY_FIT_DAYS} 天"
                    f"池化拟合失败（{note}）"
                )
            elif not is_curve_complete(x_pred):
                iso_failed_reason = (
                    f"预测日 {predict_date} 的 {short_feature} "
                    f"曲线缺失或含 NaN"
                )

            if iso_failed_reason is not None:
                logger.warning("应急保序失效：%s，转 LGBM 兜底", iso_failed_reason)
                return _predict_after_iso_failure(
                    conn, model_id, model_config, target_code, short_feature,
                    predict_date, data_point, dry_run,
                )

            y_pred = np.asarray(
                short_model.predict(x_pred), dtype=np.float64,
            )
            logger.info(
                "应急保序预测: %d 点 (池化 %s, %s)",
                len(y_pred), ",".join(used_days), note,
            )

            # 置信区间：近 2K 天样本外逐日回放残差分位
            d_p = _parse_date(predict_date)
            replay_days = [
                (d_p - timedelta(days=back)).strftime(_DATE_FMT)
                for back in range(n_replay, 0, -1)
            ]
            residuals = emergency_replay_residuals(
                curves, target_code, short_feature, replay_days, settings,
                model_type=model_type,
            )
            if len(residuals) == 0:
                logger.warning("无有效回放残差，置信区间退化为零宽")
            else:
                logger.info(
                    "置信区间: %d 个样本外残差 (回放 %d 天)",
                    len(residuals), len(replay_days),
                )
            q_low, q_high = settings["interval_quantiles"]
            y_lower, y_upper = residual_interval(
                y_pred, residuals, q_low, q_high,
            )

            if dry_run:
                logger.info(
                    "[DRY-RUN] 应急保序预测 %s: %d 点，将写入预测结果 "
                    "(algorithm=%d, data_type=1, confidence_type=1/2/3)",
                    predict_date, len(y_pred), EMERGENCY_ALGORITHM,
                )
                return result

            _write_predict_interval_result(
                conn, model_id, EMERGENCY_ALGORITHM, predict_date,
                y_pred, y_lower, y_upper,
                data_point=data_point, data_type=1,
            )

    except Exception as e:
        logger.exception("应急保序预测失败 model_id=%s", model_id)
        result = {"status": "failed", "errorMsg": str(e)}

    return result


def _predict_after_iso_failure(
    conn,
    model_id: int,
    model_config: Dict[str, Any],
    target_code: str,
    short_feature: str,
    predict_date: str,
    data_point: int,
    dry_run: bool,
) -> Dict[str, str]:
    """correction_type=1 保序失效兜底链：运行时 LGBM → 离线算法 4。"""
    if _runtime_lgbm_leg(
        conn, model_id, model_config, target_code, short_feature,
        predict_date, data_point, data_type=1, dry_run=dry_run,
    ):
        return {"status": "success", "errorMsg": ""}
    if _offline_lgbm_leg(model_id, predict_date, correction_type=1, dry_run=dry_run):
        return {"status": "success", "errorMsg": ""}
    return {
        "status": "failed",
        "errorMsg": (
            f"预测日 {predict_date} 应急保序与两级 LGBM 兜底均不可用："
            f"请检查 {short_feature} 与目标 {target_code} 的入库数据，"
            f"以及 model/{model_id}_{FALLBACK_OFFLINE_ALGORITHM}.pkl"
            f"（train.py --algorithm {FALLBACK_OFFLINE_ALGORITHM}）"
        ),
    }


def _predict_via_correction_fallback(
    conn,
    model_id: int,
    model_config: Dict[str, Any],
    target_code: str,
    short_feature: str,
    predict_date: str,
    data_point: int,
    correction_type: int,
    dry_run: bool,
) -> Dict[str, str]:
    """correction_type=2/3 兜底链：离线算法 4 → 运行时 LGBM。"""
    if _offline_lgbm_leg(
        model_id, predict_date, correction_type=correction_type, dry_run=dry_run,
    ):
        return {"status": "success", "errorMsg": ""}
    logger.warning(
        "离线 LightGBM 兜底失败，退到运行时 LGBM"
        "（修正输入不生效，使用原始日前披露值）"
    )
    if _runtime_lgbm_leg(
        conn, model_id, model_config, target_code, short_feature,
        predict_date, data_point,
        data_type=correction_type,
        dry_run=dry_run,
    ):
        return {"status": "success", "errorMsg": ""}
    return {
        "status": "failed",
        "errorMsg": (
            f"预测日 {predict_date} 修正触发(correction_type={correction_type})"
            f"的两级 LGBM 兜底均不可用：请检查 model/"
            f"{model_id}_{FALLBACK_OFFLINE_ALGORITHM}.pkl 与 {short_feature} "
            f"入库数据"
        ),
    }
