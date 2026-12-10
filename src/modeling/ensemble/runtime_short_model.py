# -*- coding: utf-8 -*-
"""短期腿运行时拟合（保序回归 / Theil-Sen+Bag）与融合日模拟器。

从 ``src/serving/fusion_predictor.py`` 下沉的纯逻辑（无 DB 依赖），
供预测编排（serving）与训练视图评估（trainer，``train.py --algorithm
-1`` 的测试集回放）共用：

- ``fit_short_pooled_window``：池化预测日前 ``EMERGENCY_FIT_DAYS`` 天
  点对拟合短期 mapper（仅剔 NaN，无质量门槛；mapper 由
  ``resolve_short_mapper`` 按目标类型解析）。**生产正式流程**（池化
  拟合转正，docs/应急版本.md）：融合 -1 短腿、算法 7 与应急路径统一
  走池化，单日拟合 ``fit_short_for_day`` 已不在生产调用链中（保留供
  experiment_local 回放脚本使用）；
- ``is_curve_usable``：预测输入门槛（缺失 / NaN / 卡值判定）；
- ``make_day_simulator``：装配单日 (y_true, y_short, y_long)，供
  ``simulate_fusion_backtest`` 逐日在线融合回放（短腿池化拟合）；
- ``is_curve_complete``：预测输入可用性判定（存在且无 NaN，不查卡值）；
- ``pooled_window_report``：池化窗口逐日可用性诊断文本（缺失特征侧
  还是目标侧），供日志与降级标记使用；
- ``emergency_replay_residuals``：逐日样本外回放收集残差（置信区间
  与训练视图评估共用）。

短期数据集结束日规则（docs/实时电价预测修改.md §10）：``biz_price_model
type='day'``（实时电价目标）的价格披露链路滞后一天，其短期数据集结束日
**按 D-1 目标电价的可得性滑动**——D-1 目标可得则结束于 D-1，不可得才
滑到 D-2（窗口长度不变，仅结束日滑动）；其余类型（'dayPrev' 日前电价、
空值）恒结束于 D-1。判定发生在每个短期数据集构造点（应急池化 / 应急
回放残差 / 训练视图回放 / 融合池化拟合 / 算法 7），逐日解析。见
``resolve_short_end_offset``。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging import get_logger
from src.modeling.ensemble.backtest import DayPrediction
from src.modeling.ensemble.long_short_fusion import (
    SHORT_MAPPER_ISOTONIC,
    SHORT_MAPPER_THEIL_BAG,
    resolve_short_mapper,
)
from src.modeling.ensemble.runtime_long_model import runtime_long_predict
from src.modeling.models import create_model

logger = get_logger("runtime_short_model")

#: 兼容旧名：默认（isotonic）短期模型算法编号。
SHORT_ALGORITHM = 7
SHORT_ALGORITHM_ISOTONIC = 7
#: Theil-Sen + 点级 bootstrap 短期模型算法编号（内部使用，不落库）。
SHORT_ALGORITHM_THEIL_BAG = 8

#: 应急版保序拟合回看天数（需求固定"预测日的前三天"）。
EMERGENCY_FIT_DAYS = 3

#: 短期数据集结束日偏移**上界**（docs/实时电价预测修改.md §10）：
#: biz_price_model type='day'（实时电价目标）的价格披露链路滞后一天，其
#: 结束日可能在 D-1/D-2 间滑动，最坏情况取 D-2；其余类型（'dayPrev'
#: 日前电价、空值）恒为 D-1。取数窗口按该上界装载，实际拟合日由
#: ``resolve_short_end_offset`` 按 D-1 目标可得性逐日解析。
SHORT_DATASET_SHIFTED_MODEL_TYPES = {"day"}

_DATE_FMT = "%Y-%m-%d"


@lru_cache(maxsize=1024)
def _parse_date(day: str):
    """解析 ``YYYY-MM-DD``（带缓存：同一预测日多处调用只 strptime 一次）。"""
    return datetime.strptime(day, _DATE_FMT).date()


def short_dataset_end_offset(model_type: str) -> int:
    """短期数据集结束日偏移**上界**（默认 1 = D-1；type='day' 为 2）。

    该值是取数窗口的装载上界（最坏情况），不是实际拟合日；实际结束日由
    ``resolve_short_end_offset`` 按 D-1 目标电价的可得性滑动决定。
    """
    return 2 if str(model_type or "") in SHORT_DATASET_SHIFTED_MODEL_TYPES else 1


def is_target_available(curve: Optional[np.ndarray]) -> bool:
    """该日目标电价是否可得：曲线存在且至少有一个非 NaN 值。

    对部分 NaN 宽容（与应急版"只要有值就参与拟合"及 ``fit_short_model``
    的 NaN 配对剔除一致）。非法输入（None / 不可转 float / 空数组 / 全
    NaN）一律判为不可得，由调用方保守滑到 D-2；本函数**不抛异常**。
    """
    if curve is None:
        return False
    try:
        arr = np.asarray(curve, dtype=np.float64)
    except (TypeError, ValueError) as e:
        logger.debug(
            "目标电价曲线非法（%s），按不可得处理: %r", e, type(curve),
        )
        return False
    if arr.size == 0:
        return False
    return not bool(np.isnan(arr).all())


def _resolve_end_offset_from_base(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    max_offset: int,
    base: date,
) -> int:
    """已解析 *base* 后的偏移解析（内部热路径复用，避免重复 strptime）。

    *max_offset* = ``short_dataset_end_offset(model_type)``：≤1 时直接返回
    1（不查 D-1、不打日志），等于 2 时才按 D-1 目标可得性在 1/2 间滑动。
    """
    if max_offset <= 1:
        return 1
    d_prev = (base - timedelta(days=1)).strftime(_DATE_FMT)
    if is_target_available(curves.get((target_code, d_prev))):
        logger.debug(
            "短期数据集结束日: D-1 目标 %s@%s 可得 → 结束于 D-1",
            target_code, d_prev,
        )
        return 1
    logger.debug(
        "短期数据集结束日: D-1 目标 %s@%s 不可得 → 滑动至 D-%d",
        target_code, d_prev, max_offset,
    )
    return max_offset


def resolve_short_end_offset(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    model_type: str,
    day: str,
) -> int:
    """按 D-1 目标电价可得性滑动短期数据集结束日偏移（对外 API）。

    非 'day' 类型恒返回 1（不解析日期）；'day' 先看 D-1 的目标电价是否
    可得：可得 → 1（结束于 D-1），不可得 → 2（结束于 D-2）。*day* 非法
    （无法解析为 ``YYYY-MM-DD``）时打 WARNING 并保守返回上界（= 改动前
    的 D-2 行为），**不向上冒泡异常**。
    """
    max_offset = short_dataset_end_offset(model_type)
    if max_offset <= 1:
        return 1
    try:
        base = _parse_date(day)
    except (ValueError, TypeError) as e:
        logger.warning(
            "短期数据集结束日解析失败（day=%r, %s），保守取 D-%d",
            day, e, max_offset,
        )
        return max_offset
    if not hasattr(curves, "get"):
        logger.warning(
            "短期数据集曲线索引非法（%r），保守取 D-%d", type(curves), max_offset,
        )
        return max_offset
    return _resolve_end_offset_from_base(curves, target_code, max_offset, base)


def _create_short_mapper(
    mapper: str,
    settings: Dict[str, Any],
):
    """按 mapper 名称实例化短期模型（唯一创建入口）。

    ``isotonic`` → 算法 7（保序 clip）；``theil_bag`` → 算法 8（精确
    Theil-Sen + 点级 bootstrap）。参数全部来自 ``[long_short_fusion]``。
    """
    if mapper == SHORT_MAPPER_THEIL_BAG:
        return create_model(SHORT_ALGORITHM_THEIL_BAG, {
            "bag_rounds": int(settings.get("short_bag_rounds", 30)),
            "bag_seed": int(settings.get("short_bag_seed", 20261021)),
        })
    return create_model(SHORT_ALGORITHM_ISOTONIC, {
        "increasing": bool(settings["isotonic_increasing"]),
        "out_of_bounds": "clip",
    })


def fit_short_model(
    feature_curve: np.ndarray,
    price_curve: np.ndarray,
    settings: Dict[str, Any],
    mapper: str = SHORT_MAPPER_ISOTONIC,
) -> Tuple[Optional[object], str]:
    """Quality-guarded short-model fit on one day's (feature, price) curves.

    Returns ``(model, note)``; *model* is ``None`` when a quality gate
    fails and *note* explains why.
    """
    x = np.asarray(feature_curve, dtype=np.float64)
    y = np.asarray(price_curve, dtype=np.float64)
    mask = ~(np.isnan(x) | np.isnan(y))
    n_pairs = int(mask.sum())
    min_points = int(settings["min_train_points"])
    if n_pairs < min_points:
        return None, f"有效点对 {n_pairs} < min_train_points={min_points}"
    unique_ratio = float(len(np.unique(x[mask]))) / n_pairs
    stuck_limit = float(settings["stuck_unique_ratio"])
    if unique_ratio < stuck_limit:
        return None, (
            f"特征曲线卡值（唯一值占比 {unique_ratio:.2f} < {stuck_limit}）"
        )
    if mapper == SHORT_MAPPER_THEIL_BAG and len(np.unique(x[mask])) < 2:
        return None, "Theil-Sen 需要至少 2 个唯一 X"

    model = _create_short_mapper(mapper, settings)
    model.fit(x[mask], y[mask])
    return model, f"n={n_pairs}"


def is_curve_usable(
    x: Optional[np.ndarray],
    settings: Dict[str, Any],
) -> bool:
    """Prediction-input gate: present, NaN-free, and not stuck.

    卡值（近乎常数）的特征曲线与缺失同样不可用：保序模型会把它映射成
    拟合日常数输出。与训练侧 ``fit_short_model`` 的卡值门槛保持一致。
    """
    if x is None:
        return False
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0 or np.isnan(arr).any():
        return False
    unique_ratio = float(len(np.unique(arr))) / arr.size
    return unique_ratio >= float(settings["stuck_unique_ratio"])


def fit_short_for_day(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    short_feature: str,
    day: str,
    settings: Dict[str, Any],
    model_type: str = "dayPrev",
) -> Tuple[Optional[object], Optional[str], str]:
    """Fit the short model for *day* on the fallback curves.

    自解析出的数据集结束日起按 ``short_train_fallback_days`` 逐日向前回退，
    返回 ``(model, train_day, note)``；全部失败时 model 为 None。结束日
    按 D-1 目标电价可得性滑动：`type='day'`（实时目标）D-1 目标可得则
    起于 D-1，否则起于 D-2；其余类型恒起于 D-1。见
    ``resolve_short_end_offset``。
    """
    base = _parse_date(day)
    fallback_days = max(1, int(settings["short_train_fallback_days"]))
    end_offset = _resolve_end_offset_from_base(
        curves, target_code, short_dataset_end_offset(model_type), base,
    )
    mapper = resolve_short_mapper(settings, model_type)
    for back in range(end_offset, end_offset + fallback_days):
        train_day = (base - timedelta(days=back)).strftime(_DATE_FMT)
        x = curves.get((short_feature, train_day))
        y = curves.get((target_code, train_day))
        if x is None or y is None:
            continue
        model, note = fit_short_model(x, y, settings, mapper=mapper)
        if model is not None:
            return model, train_day, note
        logger.warning("短期训练日 %s 质量不过关: %s", train_day, note)
    return None, None, "所有回退训练日均不可用"


def _collect_pooled_days(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    short_feature: str,
    day: str,
    n_days: int,
    model_type: str,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str], List[Tuple[str, str]]]:
    """池化窗口取点对，并逐日记录可用性（供拟合与诊断共用）。

    窗口结束日按 D-1 目标电价可得性滑动（`type='day'` 实时目标：可得 →
    结束于 D-1，不可得 → D-2；其余类型恒 D-1，见
    ``resolve_short_end_offset``），窗口长度 *n_days* 不变。

    返回 ``(xs, ys, used_days, diag)``；*diag* 为 ``(日期, 状态)`` 列表，
    状态取值：``n=<点数>`` / ``特征缺失`` / ``目标缺失`` /
    ``特征与目标均缺失`` / ``无有效点对(全NaN)``。
    """
    base = _parse_date(day)
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    used: List[str] = []
    diag: List[Tuple[str, str]] = []
    end_offset = _resolve_end_offset_from_base(
        curves, target_code, short_dataset_end_offset(model_type), base,
    )
    for back in range(end_offset, end_offset + max(1, int(n_days))):
        train_day = (base - timedelta(days=back)).strftime(_DATE_FMT)
        x = curves.get((short_feature, train_day))
        y = curves.get((target_code, train_day))
        if x is None or y is None:
            if x is None and y is None:
                diag.append((train_day, "特征与目标均缺失"))
            else:
                diag.append((train_day, "特征缺失" if x is None else "目标缺失"))
            continue
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        mask = ~(np.isnan(x_arr) | np.isnan(y_arr))
        if not mask.any():
            diag.append((train_day, "无有效点对(全NaN)"))
            continue
        xs.append(x_arr[mask])
        ys.append(y_arr[mask])
        used.append(train_day)
        diag.append((train_day, f"n={int(mask.sum())}"))
    return xs, ys, used, diag


def fit_short_pooled_window(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    short_feature: str,
    day: str,
    n_days: int,
    settings: Dict[str, Any],
    model_type: str = "dayPrev",
) -> Tuple[Optional[object], List[str], int, str]:
    """Pool the previous *n_days* days' (feature, price) pairs and fit the short mapper.

    池化窗口为"结束于解析出的数据集结束日的前 *n_days* 天"（默认结束于
    D-1；`type='day'` 实时目标按 D-1 目标电价可得性滑动：可得 → D-1，
    不可得 → D-2，见 ``resolve_short_end_offset``）；长度 *n_days* 不变。
    mapper 由 ``resolve_short_mapper(settings, model_type)`` 解析：默认
    isotonic，``short_mapper_by_type`` 可按目标类型覆盖为 theil_bag。

    应急版拟合规则（用户确认）：只要有值就参与拟合，不做质量门槛
    （不检查卡值/最少点数），仅剔除 NaN 点对。返回
    ``(model, used_days, n_pairs, note)``；总有效点对为 0（或 theil_bag
    下唯一 X < 2）时 model 为 None（由调用方走 LGBM 兜底）。
    """
    xs, ys, used, _ = _collect_pooled_days(
        curves, target_code, short_feature, day, n_days, model_type,
    )
    if not xs:
        return None, used, 0, f"前 {n_days} 天无有效点对"
    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    mapper = resolve_short_mapper(settings, model_type)
    if mapper == SHORT_MAPPER_THEIL_BAG and np.unique(X).size < 2:
        return None, used, int(len(X)), (
            f"pool={len(used)}天 n={len(X)} Theil-Sen 唯一 X < 2"
        )
    model = _create_short_mapper(mapper, settings)
    model.fit(X, Y)
    return model, used, int(len(X)), f"pool={len(used)}天 n={len(X)}"


def pooled_window_report(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    short_feature: str,
    day: str,
    n_days: int = EMERGENCY_FIT_DAYS,
    model_type: str = "dayPrev",
) -> str:
    """池化窗口逐日可用性诊断文本（供日志与降级标记使用）。

    例：``2026-09-24 目标缺失, 2026-09-23 目标缺失, 2026-09-22 特征缺失``。
    用于回答"保序为什么拟合不上 / 只用了两天"——直接指出每一天缺的是
    特征侧还是目标侧。窗口与 ``fit_short_pooled_window`` 同口径（结束日
    按 D-1 目标可得性滑动），故报告与拟合结果永远不会互相矛盾。
    """
    _, _, _, diag = _collect_pooled_days(
        curves, target_code, short_feature, day, n_days, model_type,
    )
    return ", ".join(f"{day_} {status}" for day_, status in diag)


def is_curve_complete(x: Optional[np.ndarray]) -> bool:
    """Emergency-path availability gate: present and NaN-free.

    仅判定能否产出完整曲线（存在且无 NaN），不做卡值等质量检查
    （与 ``is_curve_usable`` 的区别：应急版"只要有值就可以"）。
    """
    if x is None:
        return False
    arr = np.asarray(x, dtype=np.float64)
    return arr.size > 0 and not np.isnan(arr).any()


def emergency_replay_residuals(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    short_feature: str,
    days: List[str],
    settings: Dict[str, Any],
    n_days: int = EMERGENCY_FIT_DAYS,
    model_type: str = "dayPrev",
) -> np.ndarray:
    """Out-of-sample replay residuals for the emergency short path.

    逐日重演：每天用其前 *n_days* 天池化拟合短期映射（结束日按 D-1 目标
    可得性逐日滑动，见 ``resolve_short_end_offset``，仅透传 *model_type*），
    用当天
    short_feature 完整曲线预测，残差 = y_true − y_pred。任一环节
    不可用（y_true 缺失/含 NaN、拟合零点对、预测曲线不完整）则
    跳过该天。返回拼接残差数组（可能为空，调用方退化为零宽区间）。
    """
    residuals: List[np.ndarray] = []
    for day in days:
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
            curves, target_code, short_feature, day, n_days, settings,
            model_type=model_type,
        )
        if model is None:
            continue
        y_hat = np.asarray(model.predict(x_pred), dtype=np.float64)
        residuals.append(y_arr - y_hat)
    if not residuals:
        return np.array([], dtype=np.float64)
    return np.concatenate(residuals)


def make_day_simulator(
    curves: Dict[Tuple[str, str], np.ndarray],
    long_df: pd.DataFrame,
    target_code: str,
    short_feature: str,
    n_points: int,
    settings: Dict[str, Any],
    model_type: str = "dayPrev",
):
    """Build the per-day simulator consumed by ``simulate_fusion_backtest``.

    两支均为运行时模型：短期腿池化预测日前 ``EMERGENCY_FIT_DAYS`` 天点对
    现场拟合（池化拟合转正，与生产短腿同语义；结束日按 D-1 目标可得性
    逐日滑动，见 ``resolve_short_end_offset``，透传 *model_type*），
    长期腿用
    [历史起点, D-1] 数据重训 lag 特征 LGBM——每个回测日天然样本外。
    """
    def simulate(day: str) -> Optional[DayPrediction]:
        y_true = curves.get((target_code, day))
        if y_true is None or np.isnan(y_true).any():
            return None

        y_short = None
        model, _, _, _ = fit_short_pooled_window(
            curves, target_code, short_feature, day, EMERGENCY_FIT_DAYS,
            settings, model_type=model_type,
        )
        x_pred = curves.get((short_feature, day))
        if model is not None and is_curve_usable(x_pred, settings):
            y_short = model.predict(x_pred)

        y_long = runtime_long_predict(long_df, day, n_points)

        if y_short is None and y_long is None:
            return None
        return DayPrediction(
            date=day,
            y_true=y_true,
            y_short=y_short,
            y_long=y_long,
        )

    return simulate
