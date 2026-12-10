# -*- coding: utf-8 -*-
"""长短期融合预测编排 — algorithm ``-1``（及纯保序短期 ``7``）。

``run_fusion_predict``（-1，docs/浙江算法改造.md §3.4，v2 运行时长期腿）：

  1. 共享预测日输入装配（``--correction-type`` 契约不变：修正行存在性
     校验与 dayPrev 降级规则保留，仅驱动落库 data_type——融合两支均
     消费原始日前披露值，不再构造离线长期模型的特征矩阵）；
  2. [历史起点, D_p] 的 (short_feature, 日前电价) 曲线 → lag 特征长表；
  3. 数据集结束日（默认 D_p−1；实时目标 type='day' 按 D_p−1 目标电价
     可得性滑动：可得 → D_p−1，不可得 → D_p−2，见
     ``resolve_short_end_offset``）起池化前 ``EMERGENCY_FIT_DAYS`` 天的
     (short_feature, 日前电价) 点对 → 现场拟合保序短期模型（池化拟合
     转正，docs/应急版本.md）；D_p 的 short_feature **原始**日前披露值
     → 短期预测曲线；
  4. 长期腿：lag 特征 LGBM 用 [历史起点, D_p−1] 全量数据现场重训并
     预测 D_p（同款 experiment_local/fusion_replay_v2.py，无离线 pkl）；
  5. 最近 2K 天逐日重演（两支均为运行时、天然样本外）→ 逆误差权重
     + 在线残差；
  6. 融合 + 残差分位区间 → 写 predict_detail（algorithm=-1，
     confidence_type 1/2/3，幂等契约与单模型预测一致）。

``run_short_predict``（7）：仅上述 3 步的短期支，点预测落库
（confidence_type=1）。

退化规则（§7.1）：短期支拟合失败或预测日特征曲线缺失/卡值 → 纯长期
输出 + WARNING；长期支历史不足或预测日特征不全 → 纯短期输出 +
WARNING；两支均不可用 → failed；回测无有效日 → 等权 + 零宽区间 +
WARNING。

应急分支（docs/应急版本.md）：``[long_short_fusion] emergency_short_only``
开启时 ``run_fusion_predict`` 转发 ``run_emergency_short_predict``
（纯保序前三天池化拟合 + 样本外回放残差区间，修正触发与保序失效
走 LGBM 兜底链，统一以 algorithm=-1 落库）；关闭时走上述融合流程。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import get_config
from src.common.logging import get_logger
from src.db.connection import get_connection
from src.db.data_rules import get_relevant_data_columns, resolve_data_point
from src.db.operations import query_to_dataframe
from src.db.schema import TABLE_ORIGINAL
from src.modeling.ensemble.backtest import simulate_fusion_backtest
from src.modeling.ensemble.long_short_fusion import (
    residual_interval,
    resolve_short_mapper,
    validate_fusion_settings,
)
from src.modeling.ensemble.runtime_long_model import (
    add_lag_features,
    curves_to_long_df,
    runtime_long_predict,
)
from src.modeling.ensemble.runtime_short_model import (
    EMERGENCY_FIT_DAYS,
    SHORT_ALGORITHM,
    fit_short_pooled_window,
    is_curve_usable,
    make_day_simulator,
    short_dataset_end_offset,
)
from src.modeling.models import create_model
from src.serving.common import (
    load_base_params,
    load_model_config,
    probe_predict_row_data_point,
)
from src.serving.predictor import (
    _assemble_predict_inputs,
    _write_predict_interval_result,
    _write_predict_result,
)

logger = get_logger("fusion_predictor")

FUSION_ALGORITHM = -1

_DATE_FMT = "%Y-%m-%d"


def _parse_date(day: str):
    return datetime.strptime(day, _DATE_FMT).date()


# ---------------------------------------------------------------------------
# Data loading (raw curves over a date window)
# ---------------------------------------------------------------------------


def _load_window_data(
    conn,
    index_codes: List[str],
    start_date: str,
    end_date: str,
    data_point: int = 96,
) -> pd.DataFrame:
    """Load raw curves over a date window (source NULL-first priority).

    Same row-priority rule as the predict path (``DISTINCT ON`` +
    ``source NULLS FIRST``).  Adds a normalized ``_date`` string column
    for per-day slicing.
    """
    data_cols = get_relevant_data_columns(data_point)
    cols_str = ", ".join(data_cols)
    codes_in = ", ".join(f"'{c}'" for c in index_codes)

    sql = f"""
        SELECT DISTINCT ON (index_code, data_date)
               index_code, data_date, {cols_str}
        FROM {TABLE_ORIGINAL}
        WHERE index_code IN ({codes_in})
          AND data_date >= '{start_date}' AND data_date <= '{end_date}'
          AND (source IS NULL OR source = 1)
        ORDER BY index_code, data_date, source NULLS FIRST
    """
    df = query_to_dataframe(conn, sql)
    if df.empty:
        return df
    df = df.copy()
    df["_date"] = df["data_date"].astype(str).str[:10]
    return df


def _build_curve_index(
    window_df: pd.DataFrame,
    data_point: int,
) -> Dict[Tuple[str, str], np.ndarray]:
    """Map ``(index_code, 'YYYY-MM-DD')`` -> curve ndarray (slot order)."""
    curves: Dict[Tuple[str, str], np.ndarray] = {}
    if window_df.empty:
        return curves
    cols = get_relevant_data_columns(data_point)
    for _, row in window_df.iterrows():
        key = (str(row["index_code"]), str(row["_date"]))
        vals = pd.to_numeric(row[cols], errors="coerce")
        curves[key] = vals.to_numpy(dtype=np.float64)
    return curves


def _history_start(time_slots: List[Dict[str, str]]) -> str:
    """长期腿历史起点 = 模型训练区间最早 startDate（v2 重放验证同款）。"""
    starts = [str(s.get("startDate") or "").strip() for s in time_slots or []]
    starts = [s for s in starts if s]
    if not starts:
        raise ValueError("模型 time_slots 为空：无法确定长期腿历史起点")
    return min(starts)


# ---------------------------------------------------------------------------
# Main orchestrator: fusion (algorithm -1)
# ---------------------------------------------------------------------------


def run_fusion_predict(
    model_id: int,
    predict_date: str,
    correction_type: int = 1,
    dry_run: bool = False,
) -> Dict[str, str]:
    """Long-short fusion prediction for one D+1 day (algorithm -1).

    Parameters
    ----------
    model_id, predict_date, correction_type, dry_run
        Same contract as :func:`src.serving.predictor.run_predict`.
        ``correction_type`` 仅驱动落库 data_type（含修正行存在性校验
        与 dayPrev 降级规则）；两支模型均消费原始日前披露值。
    """
    config = get_config()
    try:
        settings = validate_fusion_settings(
            config.get_long_short_fusion_settings()
        )
    except ValueError as e:
        return {"status": "failed", "errorMsg": str(e)}

    if bool(settings.get("emergency_short_only", False)):
        from src.serving.emergency_predictor import run_emergency_short_predict
        return run_emergency_short_predict(
            model_id, predict_date,
            correction_type=correction_type, dry_run=dry_run,
            settings=settings,
        )

    db_params = config.get_db_connection_params()
    result: Dict[str, str] = {"status": "success", "errorMsg": ""}

    try:
        with get_connection(db_params) as conn:
            # Step 1: shared predict-day assembly (correction contract intact)
            inputs = _assemble_predict_inputs(
                conn, model_id, predict_date, correction_type,
            )
            target_code = inputs.target_code
            data_point = inputs.data_point
            short_feature = settings["short_feature"]
            n_points = len(get_relevant_data_columns(data_point))

            # Step 2: raw curves [历史起点, D_p] -> lag-feature long table
            history_start = _history_start(inputs.time_slots)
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

            # Short leg for D_p (raw day-ahead disclosure of short_feature)
            # 池化拟合转正（docs/应急版本.md）：与应急路径同语义，池化预测日
            # 前 EMERGENCY_FIT_DAYS 天点对现场拟合（结束日按 D-1 目标可得性
            # 滑动），单日拟合废弃。
            model_type = inputs.model_config["type"]
            short_mapper = resolve_short_mapper(settings, model_type)
            short_model, short_used_days, short_n_pairs, short_note = (
                fit_short_pooled_window(
                    curves, target_code, short_feature, predict_date,
                    EMERGENCY_FIT_DAYS, settings, model_type=model_type,
                )
            )
            y_short: Optional[np.ndarray] = None
            if short_model is not None:
                x_pred = curves.get((short_feature, predict_date))
                if is_curve_usable(x_pred, settings):
                    y_short = short_model.predict(x_pred)
                    logger.info(
                        "短期支: mapper=%s 池化窗口 %s (%s, n=%d), 预测 %d 点",
                        short_mapper, ",".join(short_used_days), short_note,
                        short_n_pairs, len(y_short),
                    )
                else:
                    logger.warning(
                        "预测日 %s 的 %s 原始曲线缺失/含 NaN/卡值，短期支退化",
                        predict_date, short_feature,
                    )
            else:
                logger.warning(
                    "预测日 %s 短期模型拟合失败（%s），本次退化为纯长期",
                    predict_date, short_note,
                )

            # Long leg for D_p: runtime-retrained lag-feature LGBM
            y_long = runtime_long_predict(long_df, predict_date, n_points)
            if y_long is not None:
                logger.info(
                    "长期支: 运行时重训 LGBM 预测 %d 点 "
                    "(训练 [历史起点 %s, %s], data_point=%s)",
                    len(y_long), history_start,
                    (datetime.strptime(predict_date, _DATE_FMT)
                     - timedelta(days=1)).strftime(_DATE_FMT),
                    data_point,
                )
            else:
                logger.warning(
                    "预测日 %s 长期支不可用（历史不足或 %s 曲线不满 %d 点），"
                    "本次退化为纯短期",
                    predict_date, short_feature, n_points,
                )

            if y_short is None and y_long is None:
                raise ValueError(
                    f"预测日 {predict_date} 短期支与长期支均不可用："
                    f"请检查 {short_feature} 与目标 {target_code} 的入库数据"
                )

            # Step 5: day-by-day backtest -> weights + residuals
            k = int(settings["error_window_days"])
            n_backtest = 2 * k
            d_p = _parse_date(predict_date)
            backtest_days = [
                (d_p - timedelta(days=back)).strftime(_DATE_FMT)
                for back in range(n_backtest, 0, -1)
            ]
            simulate = make_day_simulator(
                curves, long_df, target_code, short_feature,
                n_points, settings, model_type=model_type,
            )
            bt = simulate_fusion_backtest(
                backtest_days,
                simulate,
                k=k,
                eps=float(settings["error_eps"]),
                floor=float(settings["short_weight_floor"]),
                cap=float(settings["short_weight_cap"]),
            )
            if bt.degraded_equal_weights:
                logger.warning(
                    "误差回测退化：最近 %d 天缺少足够的短期或长期误差，"
                    "融合退化为等权 (0.5/0.5)", k,
                )
            else:
                logger.info(
                    "逆误差权重: w_short=%.4f w_long=%.4f "
                    "(e_short=%.4f e_long=%.4f, K=%d)",
                    bt.weights[0], bt.weights[1],
                    bt.e_short, bt.e_long, k,
                )
            if bt.n_residual_days == 0:
                logger.warning("无有效回测残差，置信区间退化为零宽")

            # Step 6: fuse + residual-quantile interval
            if y_short is not None and y_long is not None:
                fusion = create_model(FUSION_ALGORITHM, dict(settings))
                y_fused, w_short, w_long = fusion.combine(
                    y_short, y_long, bt.e_short, bt.e_long,
                )
            elif y_long is not None:
                y_fused, w_short, w_long = y_long, 0.0, 1.0
            else:
                y_fused, w_short, w_long = y_short, 1.0, 0.0

            q_low, q_high = settings["interval_quantiles"]
            y_lower, y_upper = residual_interval(
                y_fused, bt.residuals, q_low, q_high,
            )

            if dry_run:
                logger.info(
                    "[DRY-RUN] 融合预测 %s: %d 点, w_short=%.4f "
                    "(短期=%s, 长期=%s, 回测残差 %d 天)",
                    predict_date, len(y_fused), w_short,
                    "有" if y_short is not None else "退化",
                    "有" if y_long is not None else "退化",
                    bt.n_residual_days,
                )
                logger.info(
                    "[DRY-RUN] 将写入 %s 的预测结果 "
                    "(algorithm=%d, data_type=%d, confidence_type=1/2/3)",
                    predict_date, FUSION_ALGORITHM,
                    inputs.effective_correction_type,
                )
                return result

            _write_predict_interval_result(
                conn, model_id, FUSION_ALGORITHM, predict_date,
                y_fused, y_lower, y_upper,
                data_point=data_point,
                data_type=inputs.data_type,
            )

    except Exception as e:
        logger.exception("长短期融合预测失败 model_id=%s", model_id)
        result = {"status": "failed", "errorMsg": str(e)}

    return result


# ---------------------------------------------------------------------------
# Main orchestrator: standalone short-term (algorithm 7)
# ---------------------------------------------------------------------------


def run_short_predict(
    model_id: int,
    predict_date: str,
    dry_run: bool = False,
) -> Dict[str, str]:
    """Standalone short-term prediction (algorithm 7).

    Pools the ``EMERGENCY_FIT_DAYS`` days before the resolved dataset-end
    day（默认 D-1；实时目标 type='day' 按 D-1 目标电价可得性滑动到
    D-2，池化拟合转正——与应急/融合短腿同语义）and predicts from the
    predict day's **raw** short-feature disclosures. 映射器由
    ``short_mapper`` / ``short_mapper_by_type`` 决定（缺省 isotonic，
    实时可切 theil_bag）。Point prediction only — no confidence interval
    (that is a fusion-only output).
    """
    config = get_config()
    try:
        settings = validate_fusion_settings(
            config.get_long_short_fusion_settings()
        )
    except ValueError as e:
        return {"status": "failed", "errorMsg": str(e)}

    db_params = config.get_db_connection_params()
    result: Dict[str, str] = {"status": "success", "errorMsg": ""}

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

            model_type = model_config["type"]
            short_mapper = resolve_short_mapper(settings, model_type)
            # max_offset = 结束日偏移上界（type='day' 为 2），仅用于确定取数
            # 窗口；实际结束日由纯函数按 D-1 目标可得性滑动。池化拟合转正：
            # 取数窗口覆盖池化的 EMERGENCY_FIT_DAYS 天。
            max_offset = short_dataset_end_offset(model_type)
            d_p = _parse_date(predict_date)
            window_start = (
                d_p - timedelta(days=EMERGENCY_FIT_DAYS + max_offset - 1)
            ).strftime(_DATE_FMT)
            window_df = _load_window_data(
                conn, codes, window_start, predict_date, data_point=data_point,
            )
            curves = _build_curve_index(window_df, data_point)

            x_pred = curves.get((short_feature, predict_date))
            if not is_curve_usable(x_pred, settings):
                raise ValueError(
                    f"预测日 {predict_date} 的 {short_feature} "
                    f"原始曲线缺失、含 NaN 或卡值"
                )
            short_model, short_used_days, short_n_pairs, short_note = (
                fit_short_pooled_window(
                    curves, target_code, short_feature, predict_date,
                    EMERGENCY_FIT_DAYS, settings, model_type=model_type,
                )
            )
            if short_model is None:
                raise ValueError(f"短期模型拟合失败：{short_note}")
            y_short = short_model.predict(x_pred)
            logger.info(
                "短期模型预测完成: %d 点 (mapper=%s, 池化窗口 %s, %s, n=%d)",
                len(y_short), short_mapper, ",".join(short_used_days),
                short_note, short_n_pairs,
            )

            if dry_run:
                logger.info(
                    "[DRY-RUN] 短期模型预测 %s: %d 点 (mapper=%s)，"
                    "将写入预测结果 (algorithm=%d, confidence_type=1)",
                    predict_date, len(y_short), short_mapper, SHORT_ALGORITHM,
                )
                return result

            _write_predict_result(
                conn, model_id, SHORT_ALGORITHM, predict_date, y_short,
                data_point=data_point, data_type=1,
            )

    except Exception as e:
        logger.exception("短期模型预测失败 model_id=%s", model_id)
        result = {"status": "failed", "errorMsg": str(e)}

    return result
