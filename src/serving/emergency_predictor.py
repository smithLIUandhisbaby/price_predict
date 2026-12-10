# -*- coding: utf-8 -*-
"""应急短期模型预测编排 — ``emergency_short_only`` 开启时的 -1 生产槽位。

docs/应急版本.md：预测入口只输出短期 mapper 结果——用预测日前
``EMERGENCY_FIT_DAYS``（3）天的 (short_feature, 日前电价) 点对池化拟合
（仅剔 NaN，无质量门槛），X 仍为 ``[long_short_fusion] short_feature``
（浙江竞价空间）。mapper 默认 isotonic（保序 clip），可由
``short_mapper_by_type`` 按 ``biz_price_model.type`` 覆盖为 theil_bag
（精确 Theil-Sen + 点级 bootstrap，docs 见 theil_bag短腿改造计划.md）。
置信区间 = 近 2K 天样本外逐日回放残差分位
（复用 ``residual_interval`` 与 ``interval_quantiles``）。type='day'
实时目标（docs/实时电价预测修改.md §10）的池化窗口按 D-1 目标电价可得性
滑动：D-1 目标可得 → [D-3, D-1]，不可得 → [D-4, D-2]。

短特征重算修正（docs/竞价空间+修正计划.md）：``[long_short_fusion]
recompute_short_feature`` 开启时，主路径在拟合前按
``[computed_boundary_formula]`` 公式重算窗口内每天的 short_feature 曲线，
其中 puwld 子指标先经前三天预测替代修正（D-1~D-3 预测曲线逐点均值，
实际值不参与；见 ``src/modeling/correction/short_feature_recompute.py``）；
修正后的预测日曲线另落 ``biz_price_model_predict_daily_detail``
（correction_type=2）备查。LGBM 兜底腿不消费重算曲线。

LGBM 兜底链（用户确认的优先级）：

* correction_type=1 保序失效 → 运行时 LGBM（每日重训长腿）→
  离线算法 4（``model/{model_id}_4.pkl``）；
* correction_type=2/3 修正触发 → 离线算法 4（唯一真正消费修正后
  特征的路径）→ 运行时 LGBM（修正不生效，WARNING）。

所有路径统一以 ``algorithm=-1`` 落库（-1 为生产结果槽位，前端按其
取数，与内部实际产出模型无关）。保序失效的兜底产出与保序共用
``(model_id, -1, 日期, data_type)`` 槽位，**光看库无法区分二者**，因此
失效时额外做两件事：日志打 ERROR 级并带 ``FALLBACK_MARK`` 前缀，同时
向 ``biz_price_model_training_log`` 落一条 ``mark=FALLBACK_MARK`` 的日志
行（含产出路径、失效原因、池化窗口逐日诊断——指出每天缺的是特征侧还是
目标侧）。池化窗口不完整（有值但少于 ``EMERGENCY_FIT_DAYS`` 天）也打
WARNING 并附同一份诊断。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.common.config import get_config
from src.common.db_logger import write_model_log
from src.common.logging import get_logger
from src.db.connection import get_connection
from src.db.data_rules import get_relevant_data_columns, resolve_data_point
from src.modeling.correction.runner import _write_correction
from src.modeling.correction.short_feature_recompute import (
    CORRECTION_HISTORY_DAYS,
    recompute_extra_codes,
    recompute_short_feature_curves,
)
from src.modeling.ensemble.long_short_fusion import (
    SHORT_MAPPER_THEIL_BAG,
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
    emergency_replay_residuals,
    fit_short_pooled_window,
    is_curve_complete,
    pooled_window_report,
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
#: 保序降级标记（写入 ``biz_price_model_training_log.mark``）：兜底产出
#: 与保序共用同一个 ``(model_id, -1, 日期, data_type)`` 落库槽位，库里
#: 无法区分二者，故落一条带该 mark 的日志行使其事后可辨识。
FALLBACK_MARK = "-1_predict_fallback"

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


def _curve_diag(arr) -> str:
    """曲线诊断摘要：min/max/均值/唯一值数（直线判定的关键证据）。"""
    a = np.asarray(arr, dtype=np.float64)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return "empty"
    uniq = np.unique(np.round(a, 6)).size
    return (
        f"min={a.min():.1f} max={a.max():.1f} mean={a.mean():.1f} "
        f"unique={uniq}"
    )


def _log_prediction_diagnostics(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    short_feature: str,
    predict_date: str,
    used_days,
    x_pred,
    y_pred,
    short_model,
    mapper: str = "isotonic",
) -> None:
    """预测输入/输出诊断日志：定位"近似直线"输出的成因。

    直线的三种典型来源，逐项留证：
    * 预测日特征卡值（x_pred unique≈1）；
    * 预测日特征超出池化训练 X 范围——isotonic 被
      ``out_of_bounds="clip"`` 裁剪（直线输出的典型来源）；theil_bag
      按全局稳健斜率线性外推（不裁剪）；
    * 池化拟合塌缩（模型输出范围 lo~hi 几乎重合）。
    仅记日志，任何诊断失败不阻断预测。
    """
    try:
        x = np.asarray(x_pred, dtype=np.float64)
        y = np.asarray(y_pred, dtype=np.float64)
        logger.info("短期模型 mapper=%s", mapper)
        mapper_info = getattr(short_model, "get_mapper_info", None)
        if mapper == SHORT_MAPPER_THEIL_BAG and callable(mapper_info):
            info = mapper_info()
            logger.info(
                "Theil-Sen 系数 alpha=%.4f beta=%.4f (n=%d, bag=%d, skipped=%d)",
                info["alpha"], info["beta"], info["n_pairs"],
                info["bag_used"], info["bag_skipped"],
            )
        logger.info(
            "输入诊断 预测日 %s %s: %s",
            predict_date, short_feature, _curve_diag(x),
        )
        if not used_days:
            return
        train_x = np.concatenate([
            np.asarray(curves[(short_feature, d)], dtype=np.float64)
            for d in used_days if (short_feature, d) in curves
        ])
        train_y = np.concatenate([
            np.asarray(curves[(target_code, d)], dtype=np.float64)
            for d in used_days if (target_code, d) in curves
        ])
        logger.info(
            "输入诊断 池化训练 [%s] X: %s | Y: %s",
            ",".join(used_days), _curve_diag(train_x), _curve_diag(train_y),
        )
        if train_x.size == 0 or x.size == 0 or np.isnan(train_x).all():
            return
        xmin = float(np.nanmin(train_x))
        xmax = float(np.nanmax(train_x))
        clipped = int(np.nansum((x < xmin) | (x > xmax)))
        if clipped:
            if mapper == SHORT_MAPPER_THEIL_BAG:
                logger.warning(
                    "输入诊断 预测日特征 %d/%d 点超出池化训练范围 "
                    "[%.1f, %.1f]，将由 Theil-Sen 全局斜率线性外推 "
                    "(mapper=theil_bag)",
                    clipped, x.size, xmin, xmax,
                )
            else:
                logger.warning(
                    "输入诊断 预测日特征 %d/%d 点超出池化训练范围 "
                    "[%.1f, %.1f]，将被 out_of_bounds=clip 裁剪"
                    "（直线输出的典型来源）",
                    clipped, x.size, xmin, xmax,
                )
        grid = np.linspace(xmin, xmax, num=33)
        out = np.asarray(short_model.predict(grid), dtype=np.float64)
        logger.info(
            "输入诊断 短期模型输出范围 (mapper=%s): %.1f ~ %.1f (X∈[%.1f, %.1f])",
            mapper, float(out.min()), float(out.max()), xmin, xmax,
        )
        uniq = np.unique(np.round(y, 6)).size
        spread = float(y.max() - y.min())
        scale = max(abs(float(np.nanmean(y))), 1e-9)
        if uniq <= 3 or spread / scale < 0.01:
            logger.warning(
                "输出诊断 %s: %d 点仅 %d 个唯一值、极差 %.1f — "
                "近似直线输出 (min=%.1f max=%.1f)",
                predict_date, y.size, uniq, spread,
                float(y.min()), float(y.max()),
            )
        else:
            logger.info(
                "输出诊断 %s: %d 点 unique=%d min=%.1f max=%.1f",
                predict_date, y.size, uniq, float(y.min()), float(y.max()),
            )
    except Exception:  # pragma: no cover - 纯诊断，失败不阻断预测
        logger.debug("预测输入/输出诊断日志失败", exc_info=True)


def run_emergency_short_predict(
    model_id: int,
    predict_date: str,
    correction_type: int = 1,
    dry_run: bool = False,
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Emergency short-model prediction for one D+1 day (slot -1).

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
            # max_offset = 结束日偏移上界（type='day' 为 2），仅用于确定取数
            # 窗口；实际结束日由纯函数按 D-1 目标可得性在 D-1/D-2 间滑动。
            model_type = model_config["type"]
            mapper = resolve_short_mapper(settings, model_type)
            max_offset = short_dataset_end_offset(model_type)
            k = int(settings.get("error_window_days", 5))
            n_replay = 2 * k
            # 短特征重算修正（docs/竞价空间+修正计划.md）：开启时把公式
            # 分量 code 并入取数，并多取 CORRECTION_HISTORY_DAYS 天供
            # puwld 前三天预测替代；重算在 curves 构建后执行。
            recompute_on = bool(settings.get("recompute_short_feature", False))
            recompute_codes: list = []
            if recompute_on:
                recompute_codes = recompute_extra_codes(short_feature)
                if recompute_codes:
                    codes = list(dict.fromkeys(codes + recompute_codes))
            history_extra = (
                CORRECTION_HISTORY_DAYS
                if recompute_on and recompute_codes else 0
            )
            window_start = (
                _parse_date(predict_date)
                - timedelta(
                    days=n_replay + EMERGENCY_FIT_DAYS + max_offset - 1
                    + history_extra
                )
            ).strftime(_DATE_FMT)
            window_df = _load_window_data(
                conn, codes, window_start, predict_date, data_point=data_point,
            )
            curves = _build_curve_index(window_df, data_point)

            # 短特征重算（puwld 前三天预测替代 + [computed_boundary_formula]
            # 公式重算）：覆写窗口内每天的 short_feature 曲线（池化训练日、
            # 回放日与预测日同一口径）；修正后的预测日曲线落库备查
            # （correction_type=2，幂等键同 correct_boundary 契约——若将来
            # correct_boundary 对 type='day' 模型写同 key 行，最后写入者胜）。
            recomputed: Dict[str, np.ndarray] = {}
            if recompute_on and recompute_codes:
                recomputed = recompute_short_feature_curves(
                    curves, short_feature, predict_date,
                )
                corrected_today = recomputed.get(predict_date)
                if corrected_today is not None and not dry_run:
                    _write_correction(
                        conn, model_id, predict_date, short_feature,
                        corrected_today,
                        get_relevant_data_columns(data_point),
                    )

            x_pred = curves.get((short_feature, predict_date))
            short_model, used_days, n_pairs, note = fit_short_pooled_window(
                curves, target_code, short_feature, predict_date,
                EMERGENCY_FIT_DAYS, settings, model_type=model_type,
            )
            # 池化窗口逐日诊断：直接指出每天缺的是特征侧还是目标侧。
            # 降级与否都在此计算，避免"结果变了但不知道哪几天没数据"。
            window_report = pooled_window_report(
                curves, target_code, short_feature, predict_date,
                EMERGENCY_FIT_DAYS, model_type=model_type,
            )
            iso_failed_reason: Optional[str] = None
            if short_model is None:
                # 结束日已按 D-1 目标可得性滑动，不再写死 D-{offset}；
                # 实际候选日由下方的 window_report 逐日列出。
                iso_failed_reason = (
                    f"前 {EMERGENCY_FIT_DAYS} 天池化拟合失败（{note}）"
                )
            elif not is_curve_complete(x_pred):
                iso_failed_reason = (
                    f"预测日 {predict_date} 的 {short_feature} "
                    f"曲线缺失或含 NaN"
                )

            if iso_failed_reason is not None:
                logger.error(
                    "[%s] 应急短期模型失效 model_id=%s predict_date=%s "
                    "(mapper=%s)：%s；窗口逐日诊断: %s；转 LGBM 兜底"
                    "（产出与短期模型同槽位，已另落降级标记）",
                    FALLBACK_MARK, model_id, predict_date, mapper,
                    iso_failed_reason, window_report,
                )
                return _predict_after_iso_failure(
                    conn, model_id, model_config, target_code, short_feature,
                    predict_date, data_point, dry_run,
                    reason=iso_failed_reason, window_report=window_report,
                )

            if len(used_days) < EMERGENCY_FIT_DAYS:
                logger.warning(
                    "[%s] 应急短期模型池化窗口不完整：仅 %d/%d 天可用（%s）；"
                    "逐日诊断: %s",
                    FALLBACK_MARK, len(used_days), EMERGENCY_FIT_DAYS,
                    note, window_report,
                )

            y_pred = np.asarray(
                short_model.predict(x_pred), dtype=np.float64,
            )
            logger.info(
                "应急短期模型预测: %d 点 (mapper=%s, 池化 %s, %s)",
                len(y_pred), mapper, ",".join(used_days), note,
            )
            _log_prediction_diagnostics(
                curves, target_code, short_feature, predict_date,
                used_days, x_pred, y_pred, short_model, mapper=mapper,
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
                    "[DRY-RUN] 应急短期模型预测 %s: %d 点 (mapper=%s)，"
                    "将写入预测结果 "
                    "(algorithm=%d, data_type=1, confidence_type=1/2/3)",
                    predict_date, len(y_pred), mapper, EMERGENCY_ALGORITHM,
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


def _record_fallback_marker(
    conn,
    model_id: int,
    predict_date: str,
    producer: str,
    reason: str,
    window_report: str,
    dry_run: bool,
) -> None:
    """把保序降级事件落成一条 ``FALLBACK_MARK`` 日志行。

    兜底产出与保序写同一个 ``(model_id, -1, 日期, data_type=1)`` 槽位，
    库里无从区分；该标记让降级事后可查（也可由前端"模型日志"直接看到）。
    标记写入失败不影响已落库的预测输出，仅告警。
    """
    if dry_run:
        return
    text = "\n".join([
        f"[应急短期模型兜底] model_id={model_id} predict_date={predict_date} "
        f"data_type=1",
        f"产出路径: {producer}（algorithm={EMERGENCY_ALGORITHM} 落库）",
        f"失效原因: {reason}",
        f"窗口逐日诊断: {window_report}",
    ])
    try:
        write_model_log(conn, model_id, text, mark=FALLBACK_MARK)
    except Exception as e:
        logger.warning("保序降级标记写入失败（预测输出不受影响）: %s", e)


def _predict_after_iso_failure(
    conn,
    model_id: int,
    model_config: Dict[str, Any],
    target_code: str,
    short_feature: str,
    predict_date: str,
    data_point: int,
    dry_run: bool,
    reason: str,
    window_report: str,
) -> Dict[str, str]:
    """correction_type=1 短期模型失效兜底链：运行时 LGBM → 离线算法 4。"""
    producer: Optional[str] = None
    if _runtime_lgbm_leg(
        conn, model_id, model_config, target_code, short_feature,
        predict_date, data_point, data_type=1, dry_run=dry_run,
    ):
        producer = "运行时 LGBM（长腿现场重训）"
    elif _offline_lgbm_leg(model_id, predict_date, correction_type=1, dry_run=dry_run):
        producer = f"离线 LightGBM（算法 {FALLBACK_OFFLINE_ALGORITHM}）"

    if producer is None:
        return {
            "status": "failed",
            "errorMsg": (
                f"预测日 {predict_date} 应急保序与两级 LGBM 兜底均不可用："
                f"请检查 {short_feature} 与目标 {target_code} 的入库数据，"
                f"以及 model/{model_id}_{FALLBACK_OFFLINE_ALGORITHM}.pkl"
                f"（train.py --algorithm {FALLBACK_OFFLINE_ALGORITHM}）"
            ),
        }

    _record_fallback_marker(
        conn, model_id, predict_date, producer, reason, window_report, dry_run,
    )
    return {"status": "success", "errorMsg": ""}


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
