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
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import get_config
from src.common.db_logger import TrainingLogger
from src.common.logging import get_logger
from src.common.metrics import compute_mape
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
from src.modeling.ensemble.backtest import simulate_fusion_backtest
from src.modeling.ensemble.runtime_long_model import (
    add_lag_features,
    curves_to_long_df,
    runtime_long_loss_curve,
)
from src.modeling.ensemble.runtime_short_model import (
    EMERGENCY_FIT_DAYS,
    fit_short_pooled_window,
    is_curve_complete,
    make_day_simulator,
)

logger = get_logger("trainer")

# ---------------------------------------------------------------------------
# Algorithm registry
# ---------------------------------------------------------------------------

#: Runtime algorithms — no offline training artifact (docs/浙江算法改造.md §3.3).
#: 7 = isotonic short-term, -1 = long-short fusion; both are fitted on-site
#: during prediction (the fusion's long leg is a runtime-retrained LGBM, v2),
#: so ``train.py`` only writes placeholder training artifacts for them
#: (training record + log, no pkl).  For -1 the placeholder additionally
#: includes a long-leg LGBM loss curve (fusion itself has no convergence
#: process to show) and a test-set replay: every test day is re-predicted
#: with the full fusion pipeline (short leg + long leg + online weights)
#: and the predictions land in biz_price_model_training_detail with a
#: computed accuracy — same tables/semantics as offline algorithms.
#: 7 writes no loss curve and no test-set detail.
_RUNTIME_ALGORITHMS = {7, -1}


def _create_model(algorithm: int, params: Dict[str, Any]) -> Any:
    """Factory: create a model instance by algorithm type code.

    Kept as a thin wrapper for existing tests/imports; the single source
    of truth lives in ``src.modeling.models.create_model``.
    """
    return _factory_create_model(algorithm, params)


def _finish_runtime_log(tlog: TrainingLogger, config) -> None:
    """Best-effort DB log write; failure must not flip status (mirror offline)."""
    try:
        tlog.finish(config.get_db_connection_params())
    except Exception:
        logger.warning(
            "Training log write failed (training result unaffected)"
        )


@dataclass
class _FusionEvalResult:
    """-1 训练视图评估产物（best-effort，各字段可为空）。"""

    #: 长期腿 LGBM loss 曲线（epoch, in-sample MSE）
    loss_history: Optional[List[Tuple[int, float]]] = None
    #: 测试集回放 accuracy = 1 - MAPE（无有效测试日时为 None）
    accuracy: Optional[float] = None
    #: 测试集逐日融合预测明细（data_date + dataXXXX 列）
    detail_df: Optional[pd.DataFrame] = None
    #: train_split 留出的测试日（含回放失败被跳过的天）
    test_days: List[str] = field(default_factory=list)
    #: 回放成功、进入 accuracy/明细的测试日数
    n_test_valid: int = 0
    data_point: int = 96


def _fusion_training_eval(
    conn, model_id: int, settings: Dict[str, Any],
) -> _FusionEvalResult:
    """长期腿 loss 曲线 + 融合逐日回放测试集评估（-1 训练视图产物）。

    loss 曲线：``runtime_long_loss_curve``（time_slots 区间全量拟合，
    与预测现场重训同一套特征工程）。

    测试集：按 ``train_split`` 时序留出尾部天（与离线训练
    ``_split_dataset`` 同口径），对每个测试日**完整重放一次融合
    预测**——短期腿当日拟合、长期腿 [历史起点, D-1] 重训、在线逆
    误差权重（首个测试日前 2K 天起回放，权重历史与生产 2K 回测
    口径一致）——预测值与真实值算 MAPE → accuracy，逐日预测组装为
    明细行（``_regroup_predictions_by_date``，与离线产物同构）。

    短期数据集结束日按 D-1 目标电价可得性滑动
    （``resolve_short_end_offset``：实时目标 type='day' 在 D-1/D-2 间
    滑动，其余类型恒 D-1），与生产预测语义镜像一致。
    """
    model_config = _read_model_config(conn, model_id)
    target_code = model_config["target_code"]
    time_slots = model_config["time_slots"]
    short_feature = str(settings["short_feature"])

    base_params = _read_base_params(conn, model_id)
    train_ratio = _resolve_train_ratio(base_params)
    target_row_dp = _probe_target_row_data_point(conn, target_code, time_slots)
    data_point = resolve_data_point(base_params, row_data_point=target_row_dp)

    raw_df = _load_data(
        conn, [target_code, short_feature], time_slots, data_point=data_point,
    )

    data_cols = get_relevant_data_columns(data_point)
    curves: Dict[Tuple[str, str], np.ndarray] = {}
    for _, row in raw_df.iterrows():
        key = (str(row["index_code"]), str(row["data_date"])[:10])
        curves[key] = pd.to_numeric(
            row[data_cols], errors="coerce",
        ).to_numpy(dtype=np.float64)
    days = sorted({day for (_, day) in curves})

    long_df = add_lag_features(
        curves_to_long_df(curves, target_code, short_feature, days, data_point),
        data_point,
    )

    result = _FusionEvalResult(
        loss_history=runtime_long_loss_curve(long_df),
        data_point=data_point,
    )

    # ---- test-set replay（失败不影响 loss 曲线产物） ----
    try:
        n_days = len(days)
        n_train_days = max(1, int(n_days * train_ratio))
        test_days = days[n_train_days:]
        result.test_days = test_days
        if not test_days:
            logger.info(
                "训练窗口仅 %d 天（train_split=%.2f），无测试日，跳过融合回放",
                n_days, train_ratio,
            )
            return result

        k = max(1, int(settings["error_window_days"]))
        # 首个测试日前 2K 天起回放，让每个测试日的在线权重有诚实历史
        replay_start = max(0, days.index(test_days[0]) - 2 * k)
        replay_days = days[replay_start:]
        simulate = make_day_simulator(
            curves, long_df, target_code, short_feature, data_point, settings,
            model_type=model_config.get("type", ""),
        )
        bt = simulate_fusion_backtest(
            replay_days, simulate, k=k,
            eps=float(settings["error_eps"]),
            floor=float(settings["short_weight_floor"]),
            cap=float(settings["short_weight_cap"]),
        )
        by_date = {rec.date: rec for rec in bt.records if rec.fused is not None}
        recs = [by_date[d] for d in test_days if d in by_date]
        result.n_test_valid = len(recs)
        if not recs:
            logger.warning(
                "测试日融合回放均无有效输出（%d 天），不写测试集产物",
                len(test_days),
            )
            return result

        y_true = np.concatenate(
            [np.asarray(r.y_true, dtype=np.float64) for r in recs]
        )
        y_pred = np.concatenate(
            [np.asarray(r.fused, dtype=np.float64) for r in recs]
        )
        mape_val = compute_mape(y_pred, y_true)
        result.accuracy = 1.0 - mape_val
        logger.info(
            "融合回放测试集: %d/%d 天有效, mape=%.6f, accuracy=%.6f",
            len(recs), len(test_days), mape_val, result.accuracy,
        )

        dates_arr = np.concatenate([
            np.repeat(rec.date, len(np.asarray(rec.fused))) for rec in recs
        ])
        slots_arr = np.tile(np.asarray(data_cols, dtype=object), len(recs))
        result.detail_df = _regroup_predictions_by_date(
            y_pred, dates_arr, data_point=data_point, time_slots=slots_arr,
        )
    except Exception:
        logger.warning(
            "融合测试集回放失败，本次不写 accuracy/测试集明细 "
            "(model_id=%s)", model_id, exc_info=True,
        )
    return result


def _compute_fusion_training_eval(
    config, model_id: int, settings: Dict[str, Any],
) -> _FusionEvalResult:
    """-1 训练视图评估（best-effort）：异常返回空结果。

    评估产物仅服务于平台训练视图，生成失败不得阻塞提示性训练
    产物的落库（既有调度不崩溃）。
    """
    try:
        with get_connection(config.get_db_connection_params()) as conn:
            return _fusion_training_eval(conn, model_id, settings)
    except Exception:
        logger.warning(
            "融合训练视图评估失败（loss 曲线/测试集均不写） "
            "(model_id=%s)", model_id, exc_info=True,
        )
        return _FusionEvalResult()


def _emergency_short_training_eval(
    conn, model_id: int, settings: Dict[str, Any],
) -> _FusionEvalResult:
    """应急保序逐日回放测试集评估（``emergency_short_only`` 开启时）。

    测试集切分与融合评估同口径（``train_split`` 时序留出尾部天），
    但每个测试日按应急生产语义重放：用其前 ``EMERGENCY_FIT_DAYS``
    天池化拟合保序模型（仅剔 NaN，无质量门槛）→ 当天
    short_feature 完整曲线预测 → MAPE。无长期腿，不产出 loss 曲线。

    短期数据集结束日按 D-1 目标电价可得性滑动
    （``resolve_short_end_offset``：实时目标 type='day' 在 D-1/D-2 间
    滑动，其余类型恒 D-1），与生产预测语义镜像一致。
    """
    model_config = _read_model_config(conn, model_id)
    target_code = model_config["target_code"]
    time_slots = model_config["time_slots"]
    short_feature = str(settings["short_feature"])

    base_params = _read_base_params(conn, model_id)
    train_ratio = _resolve_train_ratio(base_params)
    target_row_dp = _probe_target_row_data_point(conn, target_code, time_slots)
    data_point = resolve_data_point(base_params, row_data_point=target_row_dp)

    raw_df = _load_data(
        conn, [target_code, short_feature], time_slots, data_point=data_point,
    )
    data_cols = get_relevant_data_columns(data_point)
    curves: Dict[Tuple[str, str], np.ndarray] = {}
    for _, row in raw_df.iterrows():
        key = (str(row["index_code"]), str(row["data_date"])[:10])
        curves[key] = pd.to_numeric(
            row[data_cols], errors="coerce",
        ).to_numpy(dtype=np.float64)
    days = sorted({day for (_, day) in curves})

    result = _FusionEvalResult(data_point=data_point)
    n_days = len(days)
    n_train_days = max(1, int(n_days * train_ratio))
    test_days = days[n_train_days:]
    result.test_days = test_days
    if not test_days:
        logger.info(
            "训练窗口仅 %d 天（train_split=%.2f），无测试日，跳过应急回放",
            n_days, train_ratio,
        )
        return result

    preds: List[np.ndarray] = []
    trues: List[np.ndarray] = []
    valid_days: List[str] = []
    for day in test_days:
        y_true = curves.get((target_code, day))
        if y_true is None:
            continue
        y_arr = np.asarray(y_true, dtype=np.float64)
        if y_arr.size == 0 or np.isnan(y_arr).any():
            continue
        x_pred = curves.get((short_feature, day))
        if not is_curve_complete(x_pred):
            continue
        model, _, _, _ = fit_short_pooled_window(
            curves, target_code, short_feature, day,
            EMERGENCY_FIT_DAYS, settings,
            model_type=model_config.get("type", ""),
        )
        if model is None:
            continue
        preds.append(np.asarray(model.predict(x_pred), dtype=np.float64))
        trues.append(y_arr)
        valid_days.append(day)

    result.n_test_valid = len(valid_days)
    if not valid_days:
        logger.warning(
            "测试日应急保序回放均无有效输出（%d 天），不写测试集产物",
            len(test_days),
        )
        return result

    y_pred = np.concatenate(preds)
    y_true_all = np.concatenate(trues)
    mape_val = compute_mape(y_pred, y_true_all)
    result.accuracy = 1.0 - mape_val
    logger.info(
        "应急保序回放测试集: %d/%d 天有效, mape=%.6f, accuracy=%.6f",
        len(valid_days), len(test_days), mape_val, result.accuracy,
    )

    dates_arr = np.concatenate([
        np.repeat(day, len(p)) for day, p in zip(valid_days, preds)
    ])
    slots_arr = np.tile(np.asarray(data_cols, dtype=object), len(valid_days))
    result.detail_df = _regroup_predictions_by_date(
        y_pred, dates_arr, data_point=data_point, time_slots=slots_arr,
    )
    return result


def _compute_emergency_short_training_eval(
    config, model_id: int, settings: Dict[str, Any],
) -> _FusionEvalResult:
    """应急保序训练视图评估（best-effort）：异常返回空结果。"""
    try:
        with get_connection(config.get_db_connection_params()) as conn:
            return _emergency_short_training_eval(conn, model_id, settings)
    except Exception:
        logger.warning(
            "应急保序训练视图评估失败（测试集不写）(model_id=%s)",
            model_id, exc_info=True,
        )
        return _FusionEvalResult()


def _log_runtime_test_eval(
    tlog, eval_result: _FusionEvalResult, section_name: str, label: str,
) -> None:
    """测试集回放日志段（融合/应急保序共用，口径一致）。"""
    if not eval_result.test_days:
        tlog.info("训练窗口天数不足，无测试日（train_split 留出为空）")
    elif eval_result.accuracy is not None:
        tlog.info(
            f"测试日 {eval_result.n_test_valid}/"
            f"{len(eval_result.test_days)} 天有效（train_split 留出）"
        )
        tlog.info(
            f"测试集 mape={1.0 - eval_result.accuracy:.6f}, "
            f"accuracy={eval_result.accuracy:.6f}"
        )
        tlog.finish_section(section_name, eval_result.accuracy * 100)
    else:
        tlog.info(
            f"[警告] 测试日{label}回放均无有效输出或回放异常，本次不写 "
            "accuracy/测试集明细"
        )
    if eval_result.accuracy is None:
        tlog.finish_section(section_name)


def _train_runtime_algorithm(
    model_id: int, algorithm: int, dry_run: bool = False,
) -> Dict[str, str]:
    """运行时算法（7/-1）训练入口：前置校验 + 训练产物落库。

    算法 7/-1 无离线训练产物（融合的长期腿为运行时重训 LGBM，v2），
    训练时：

    1. 校验 ``[long_short_fusion]`` 配置段存在且启用（失败即 failed）；
    2. -1：训练视图评估（best-effort，失败不阻塞落库）——
       a. 长期腿同款 lag 特征 LGBM loss 曲线（融合本身无收敛过程，
          平台训练视图展示长期腿 LGBM 的曲线）；
       b. 测试集逐日完整重放融合预测（短期腿当日拟合 + 长期腿
          [历史起点, D-1] 重训 + 在线逆误差权重，与生产语义一致）
          → accuracy + ``biz_price_model_training_detail`` 逐日明细
          （与离线训练产物同表同构）；7 无曲线与测试集概念；
    3. 写训练产物，保证平台训练视图有内容可显示：
       ``biz_price_model_training`` 一条记录（-1 评估成功时 accuracy
       为回放结果、否则 NULL；run_status='completed'；model_path 恒为
       NULL——运行时算法无离线 pkl）+ 训练日志 + （-1）loss 曲线/
       测试集明细；同时清除该 (model_id, algorithm) 的旧 loss 曲线与
       训练明细行（旧算法时代 7=HistoricalMean、-1=Stacking 的过期
       产物）。
    """
    config = get_config()
    from src.modeling.ensemble.long_short_fusion import validate_fusion_settings

    result: Dict[str, str] = {"status": "success", "errorMsg": ""}

    # 配置段缺失/未启用由下方 validate_fusion_settings 统一报错；
    # 这里只预读应急开关以决定提示与评估分支。
    emergency_short = (
        algorithm == -1
        and bool(config.get_long_short_fusion_settings()
                 .get("emergency_short_only", False))
    )

    if algorithm == -1:
        if emergency_short:
            hint = (
                "应急保序(-1, emergency_short_only=true)为运行时算法，"
                "无离线训练：预测请执行 python scripts/predict.py "
                "--algorithm -1（预测日前三天池化拟合保序模型 + 样本外"
                "回放残差置信区间，修正触发与保序失效走 LGBM 兜底）；"
                "训练时逐日重放应急保序预测写入测试集评估结果"
                "（无长期腿 loss 曲线）"
            )
        else:
            hint = (
                "长短期融合(-1)为运行时算法，无离线训练："
                "预测请执行 python scripts/predict.py --algorithm -1"
                "（现场拟合保序短期模型，长期腿为每日重训的运行时 LGBM，"
                "逆误差加权融合）；训练时拟合长期腿同款 LGBM 生成 loss 曲线，"
                "并逐日重放融合预测写入测试集评估结果"
            )
    else:
        hint = (
            "保序短期(7)为运行时算法，无离线训练：预测时用前一日数据现场拟合，"
            "请执行 python scripts/predict.py --algorithm 7"
        )
    logger.info("%s (model_id=%s)", hint, model_id)

    tlog = TrainingLogger(model_id)
    tlog.start("模型训练任务启动")
    tlog.section("运行时算法")
    tlog.info(hint)

    try:
        settings = validate_fusion_settings(
            config.get_long_short_fusion_settings()
        )
    except ValueError as e:
        tlog.info(f"[错误] {str(e)}")
        _finish_runtime_log(tlog, config)
        return {"status": "failed", "errorMsg": str(e)}

    tlog.info(
        "配置校验通过：[long_short_fusion] 已启用 "
        f"(short_feature={settings['short_feature']}, "
        f"K={settings['error_window_days']})"
    )
    if algorithm == -1:
        if emergency_short:
            tlog.info(
                "应急模式（emergency_short_only=true）：测试集逐日应急"
                "保序回放（train_split 留出尾部天，每个测试日用其前三天"
                "池化拟合后预测当天）；无长期腿 loss 曲线"
            )
        else:
            tlog.info(
                "训练视图评估：长期腿 LGBM loss 曲线（time_slots 区间同款"
                "特征工程）+ 测试集逐日融合重放（train_split 留出尾部天，"
                "每个测试日按生产语义样本外预测）"
            )
    else:
        tlog.info("无离线训练：不保存 model pkl，无训练 loss 曲线")
    tlog.finish_section("运行时算法")

    eval_result: Optional[_FusionEvalResult] = None
    if algorithm == -1:
        if emergency_short:
            eval_result = _compute_emergency_short_training_eval(
                config, model_id, settings,
            )
            tlog.section("应急保序回放测试集")
            _log_runtime_test_eval(
                tlog, eval_result, "应急保序回放测试集", "应急保序",
            )
        else:
            eval_result = _compute_fusion_training_eval(config, model_id, settings)
            tlog.section("长期腿 LGBM 拟合")
            if eval_result.loss_history:
                tlog.info(
                    f"LGBM loss 曲线: {len(eval_result.loss_history)} 点 "
                    f"(MSE {eval_result.loss_history[0][1]:.4f} → "
                    f"{eval_result.loss_history[-1][1]:.4f})"
                )
            else:
                tlog.info(
                    "[警告] 长期腿 LGBM loss 曲线未生成（历史数据不足或生成"
                    "异常），本次训练不写 loss 曲线"
                )
            tlog.finish_section("长期腿 LGBM 拟合")

            tlog.section("融合回放测试集")
            _log_runtime_test_eval(tlog, eval_result, "融合回放测试集", "融合")

    if dry_run:
        test_state = "无"
        if eval_result is not None:
            test_state = (
                f"{eval_result.n_test_valid}/{len(eval_result.test_days)} 天"
                if eval_result.test_days else "无测试日"
            )
        logger.info(
            "[DRY-RUN] 运行时算法训练完成（无离线训练），跳过训练产物写入 "
            "(model_id=%s, algorithm=%s, loss_curve=%s, test_eval=%s)",
            model_id, algorithm,
            "有" if eval_result is not None and eval_result.loss_history else "无",
            test_state,
        )
        tlog.info("[DRY-RUN] 训练完成，跳过写入")
        return result

    try:
        with get_connection(config.get_db_connection_params()) as conn:
            # Idempotent placeholder record; also clears stale loss-curve /
            # training-detail rows left by the old offline-era algorithms.
            where = f"model_id = {model_id} AND algorithm = {algorithm}"
            delete_where(
                conn, TABLE_TRAINING_LOSS_CURVE,
                f"model_id = {model_id} AND algorithm = '{algorithm}'",
            )
            delete_where(conn, TABLE_TRAINING_DETAIL, where)
            has_test_detail = (
                algorithm == -1 and eval_result is not None
                and eval_result.detail_df is not None
                and not eval_result.detail_df.empty
            )
            if has_test_detail:
                # 与离线训练同构的写入路径：训练记录（accuracy=回放结果，
                # model_path 恒为 NULL）+ 逐日测试集明细
                _write_results(
                    conn, model_id, algorithm, eval_result.accuracy, None,
                    eval_result.detail_df, data_point=eval_result.data_point,
                )
            else:
                training_df = pd.DataFrame([{
                    "model_id": model_id,
                    "algorithm": algorithm,
                    "accuracy": None,
                    "run_status": "completed",
                    "model_path": None,
                }])
                delete_and_insert(conn, training_df, TABLE_TRAINING, where)
            if eval_result is not None and eval_result.loss_history:
                _write_loss_curve(
                    conn, model_id, algorithm, eval_result.loss_history,
                )
    except Exception as e:
        logger.exception(
            "运行时算法训练产物写入失败 model_id=%s algorithm=%s",
            model_id, algorithm,
        )
        tlog.info(f"[错误] {str(e)}")
        _finish_runtime_log(tlog, config)
        return {"status": "failed", "errorMsg": str(e)}

    tlog.section("训练产物")
    if algorithm == -1 and eval_result is not None and eval_result.accuracy is not None:
        tlog.info(
            f"训练记录已写入: accuracy={eval_result.accuracy:.4f}, "
            "run_status=completed, model_path=NULL"
        )
        tlog.info(
            f"测试集明细已写入: {len(eval_result.detail_df)} 天 "
            f"({eval_result.n_test_valid}/{len(eval_result.test_days)} 有效)"
        )
    else:
        tlog.info("训练记录已写入: accuracy=NULL, run_status=completed")
        if algorithm == -1:
            tlog.info("测试集明细未写入（回放无有效输出或评估失败）")
    if algorithm == -1:
        if eval_result is not None and eval_result.loss_history:
            tlog.info(
                f"长期腿 LGBM loss 曲线已写入: "
                f"{len(eval_result.loss_history)} 点"
            )
        elif emergency_short:
            tlog.info("应急模式：无长期腿 loss 曲线")
        else:
            tlog.info("loss 曲线未写入（历史不足或生成异常）")
    else:
        tlog.info("已清除该算法的历史 loss 曲线（如有）")
    tlog.info("已清除该算法的历史训练明细行（如有）")
    tlog.finish_section("训练产物")

    _finish_runtime_log(tlog, config)
    return result


# ---------------------------------------------------------------------------
# Step 1: Read base params
# ---------------------------------------------------------------------------

def _read_base_params(conn, model_id: int) -> Dict[str, str]:
    """Read training base params from biz_price_model_training_arithmetic_base.

    Returns a dict mapping ``para_name`` → ``para_value``.  A few
    algorithm hyperparameters (alpha, max_iter, iter_step) are filled
    with sensible defaults so model factories never get KeyError.
    ``train_split``/``train_ratio`` are resolved separately by
    :func:`_resolve_train_ratio`.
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

    # Sensible defaults for keys the table may not define.
    # NOTE: train_split / train_ratio are intentionally NOT defaulted here
    # — the train/test ratio is resolved by _resolve_train_ratio() so the
    # canonical DB key (train_split) is read directly without shadowing.
    defaults = {
        "alpha": "0.01",
        "max_iter": "200",
        "iter_step": "10",
    }
    for k, v in defaults.items():
        params.setdefault(k, v)

    logger.info("Base params loaded (model_id=%s): %s", model_id, params)
    return params


def _resolve_train_ratio(base_params: Dict[str, str]) -> float:
    """Resolve the chronological train/test split ratio from base params.

    ``train_split`` is the canonical DB key (see CLAUDE.md
    ``biz_price_model_training_arithmetic_base``); ``train_ratio`` is
    accepted as a legacy alias.  A stale ``train_ratio`` row never
    shadows an explicit ``train_split``.  Falls back to ``0.8`` when
    neither key is configured.
    """
    raw = base_params.get("train_split")
    if raw is None:
        raw = base_params.get("train_ratio", 0.8)
    return float(raw)


# ---------------------------------------------------------------------------
# Step 2: Read model config
# ---------------------------------------------------------------------------

def _read_model_config(conn, model_id: int) -> Dict[str, Any]:
    """Read target_index_code, time_slots and type from biz_price_model."""
    sql = f"""
        SELECT id, target_index_code, time_slots, type
        FROM {TABLE_MODEL}
        WHERE id = {model_id}
    """
    df = pd.read_sql_query(sql, conn)
    if df.empty:
        raise ValueError(f"Model {model_id} not found in {TABLE_MODEL}")

    row = df.iloc[0]
    target_code = row["target_index_code"]
    time_slots = parse_time_slots(row["time_slots"])
    model_type = "" if pd.isna(row["type"]) else str(row["type"])

    if not target_code:
        raise ValueError(f"Model {model_id}: target_index_code is empty")
    if not time_slots:
        raise ValueError(f"Model {model_id}: time_slots is empty")

    logger.info(
        "Model config: target=%s, time_slots=%d segments, type=%r",
        target_code,
        len(time_slots),
        model_type,
    )
    return {
        "target_code": target_code,
        "time_slots": time_slots,
        "type": model_type,
    }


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


def _format_date_range(dates: np.ndarray) -> str:
    """Format the min~max date range for a dates array.

    Dates may be ``datetime.date``, ``pandas.Timestamp``, or ``str``; each
    is normalized to ``YYYY-MM-DD`` before sorting.
    """
    if len(dates) == 0:
        return "空"
    normalized = sorted({str(d)[:10] for d in dates})
    return f"{normalized[0]} ~ {normalized[-1]}"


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
    if algorithm in _RUNTIME_ALGORITHMS:
        return _train_runtime_algorithm(model_id, algorithm, dry_run=dry_run)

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
            train_ratio = _resolve_train_ratio(base_params)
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
            tlog.info(f"原始数据时间范围: {_format_date_range(raw_df['data_date'].values)}")
            tlog.finish_section("数据加载")

            # Step 5: Build X, y
            tlog.section("数据集构建")
            X, y, dates, sample_slots = _build_datasets(
                raw_df, target_code, feature_codes, return_time_slots=True,
            )
            tlog.info(f"样本总量: {X.shape[0]:,} 条")
            tlog.info(f"特征维度: {X.shape[1]}")
            tlog.info(f"样本数据时间范围: {_format_date_range(dates)}")
            tlog.finish_section("数据集构建")

            # Step 6: Split
            tlog.section("数据集划分")
            (
                X_train, X_test, y_train, y_test, dates_train, dates_test,
                slots_train, slots_test,
            ) = _split_dataset(X, y, dates, train_ratio, time_slots=sample_slots)
            tlog.info(f"训练集: {len(X_train):,} 条 ({len(X_train)/len(X)*100:.0f}%)")
            tlog.info(f"训练集时间范围: {_format_date_range(dates_train)}")
            tlog.info(f"测试集: {len(X_test):,} 条 ({len(X_test)/len(X)*100:.0f}%)")
            tlog.info(f"测试集时间范围: {_format_date_range(dates_test)}")
            tlog.finish_section("数据集划分")

            # Step 7: Create model
            algo_name = ALGORITHM_NAMES.get(algorithm, f"Algorithm-{algorithm}")

            tlog.section(algo_name)
            # Pass all base params through; each model chooses the keys it
            # understands and applies its own defaults.  This keeps the
            # trainer agnostic to algorithm-specific hyperparameters
            # (e.g. alpha for Ridge, n_estimators for LightGBM/RF).
            model_params = dict(base_params)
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
            smape_val = compute_mape(y_pred, y_test)
            accuracy = 1.0 - smape_val
            logger.info("Test mape=%.6f, accuracy=%.6f", smape_val, accuracy)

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
