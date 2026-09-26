# -*- coding: utf-8 -*-
"""短期腿运行时拟合（保序回归）与融合日模拟器。

从 ``src/serving/fusion_predictor.py`` 下沉的纯逻辑（无 DB 依赖），
供预测编排（serving）与训练视图评估（trainer，``train.py --algorithm
-1`` 的测试集回放）共用：

- ``fit_short_model`` / ``fit_short_for_day``：按生产规则现场拟合保序
  短期模型（质量门槛 + ``short_train_fallback_days`` 逐日回退）；
- ``is_curve_usable``：预测输入门槛（缺失 / NaN / 卡值判定）；
- ``make_day_simulator``：装配单日 (y_true, y_short, y_long)，供
  ``simulate_fusion_backtest`` 逐日在线融合回放。

应急版（docs/应急版本.md，``emergency_short_only`` 开关）纯逻辑：

- ``fit_short_pooled_window``：池化预测日前 ``EMERGENCY_FIT_DAYS`` 天
  点对拟合保序模型（仅剔 NaN，无质量门槛）；
- ``is_curve_complete``：预测输入可用性判定（存在且无 NaN，不查卡值）；
- ``emergency_replay_residuals``：逐日样本外回放收集残差（置信区间
  与训练视图评估共用）。

短期数据集结束日规则（docs/实时电价预测修改.md）：``biz_price_model
type='day'``（实时电价目标）的价格披露链路滞后一天，其短期数据集结束
日从 D-1 后移至 D-2（长度不变、窗口整体后移），覆盖全部短期数据集构造
点；其余类型（'dayPrev' 日前电价、空值）保持 D-1。见
``short_dataset_end_offset``。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.logging import get_logger
from src.modeling.ensemble.backtest import DayPrediction
from src.modeling.ensemble.runtime_long_model import runtime_long_predict
from src.modeling.models import create_model

logger = get_logger("runtime_short_model")

SHORT_ALGORITHM = 7

#: 应急版保序拟合回看天数（需求固定"预测日的前三天"）。
EMERGENCY_FIT_DAYS = 3

#: 短期数据集结束日偏移（docs/实时电价预测修改.md）：biz_price_model
#: type='day'（实时电价目标）的价格披露链路滞后一天，短期数据集结束日
#: 从 D-1 后移至 D-2（长度不变，窗口整体后移）；其余类型（'dayPrev'
#: 日前电价、空值）保持 D-1。适用于全部短期数据集构造点（应急池化 /
#: 融合单日拟合+回退 / 算法 7 / 各回放）。
SHORT_DATASET_SHIFTED_MODEL_TYPES = {"day"}

_DATE_FMT = "%Y-%m-%d"


def _parse_date(day: str):
    return datetime.strptime(day, _DATE_FMT).date()


def short_dataset_end_offset(model_type: str) -> int:
    """短期数据集结束日距预测日的天数（默认 1 = D-1；type='day' 为 2）。"""
    return 2 if str(model_type or "") in SHORT_DATASET_SHIFTED_MODEL_TYPES else 1


def fit_short_model(
    feature_curve: np.ndarray,
    price_curve: np.ndarray,
    settings: Dict[str, Any],
) -> Tuple[Optional[object], str]:
    """Quality-guarded isotonic fit on one day's (feature, price) curves.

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

    model = create_model(SHORT_ALGORITHM, {
        "increasing": bool(settings["isotonic_increasing"]),
        "out_of_bounds": "clip",
    })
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

    自数据集结束日（默认 D-1；`type='day'` 实时目标为 D-2，见
    ``short_dataset_end_offset``）起按 ``short_train_fallback_days`` 逐日
    向前回退，返回 ``(model, train_day, note)``；全部失败时 model 为
    None。
    """
    base = _parse_date(day)
    fallback_days = max(1, int(settings["short_train_fallback_days"]))
    end_offset = short_dataset_end_offset(model_type)
    for back in range(end_offset, end_offset + fallback_days):
        train_day = (base - timedelta(days=back)).strftime(_DATE_FMT)
        x = curves.get((short_feature, train_day))
        y = curves.get((target_code, train_day))
        if x is None or y is None:
            continue
        model, note = fit_short_model(x, y, settings)
        if model is not None:
            return model, train_day, note
        logger.warning("短期训练日 %s 质量不过关: %s", train_day, note)
    return None, None, "所有回退训练日均不可用"


def fit_short_pooled_window(
    curves: Dict[Tuple[str, str], np.ndarray],
    target_code: str,
    short_feature: str,
    day: str,
    n_days: int,
    settings: Dict[str, Any],
    model_type: str = "dayPrev",
) -> Tuple[Optional[object], List[str], int, str]:
    """Pool the previous *n_days* days' (feature, price) pairs and fit isotonic.

    池化窗口为"结束于 D-``end_offset`` 的前 *n_days* 天"（默认
    ``end_offset=1`` 即 D-1 结束；`type='day'` 实时目标为 D-2 结束，
    见 ``short_dataset_end_offset``）。

    应急版拟合规则（用户确认）：只要有值就参与拟合，不做质量门槛
    （不检查卡值/最少点数），仅剔除 NaN 点对。返回
    ``(model, used_days, n_pairs, note)``；总有效点对为 0 时 model 为
    None（由调用方走 LGBM 兜底）。
    """
    base = _parse_date(day)
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    used: List[str] = []
    end_offset = short_dataset_end_offset(model_type)
    for back in range(end_offset, end_offset + max(1, int(n_days))):
        train_day = (base - timedelta(days=back)).strftime(_DATE_FMT)
        x = curves.get((short_feature, train_day))
        y = curves.get((target_code, train_day))
        if x is None or y is None:
            continue
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        mask = ~(np.isnan(x_arr) | np.isnan(y_arr))
        if not mask.any():
            continue
        xs.append(x_arr[mask])
        ys.append(y_arr[mask])
        used.append(train_day)
    if not xs:
        return None, used, 0, f"前 {n_days} 天无有效点对"
    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    model = create_model(SHORT_ALGORITHM, {
        "increasing": bool(settings["isotonic_increasing"]),
        "out_of_bounds": "clip",
    })
    model.fit(X, Y)
    return model, used, int(len(X)), f"pool={len(used)}天 n={len(X)}"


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
    """Out-of-sample replay residuals for the emergency isotonic path.

    逐日重演：每天用其前 *n_days* 天池化拟合保序模型（结束日按
    ``short_dataset_end_offset`` 可后移，仅透传 *model_type*），用当天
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

    两支均为运行时模型：短期腿按生产规则现场拟合（结束日按
    ``short_dataset_end_offset`` 可后移，透传 *model_type*），长期腿用
    [历史起点, D-1] 数据重训 lag 特征 LGBM——每个回测日天然样本外。
    """
    def simulate(day: str) -> Optional[DayPrediction]:
        y_true = curves.get((target_code, day))
        if y_true is None or np.isnan(y_true).any():
            return None

        y_short = None
        model, _, _ = fit_short_for_day(
            curves, target_code, short_feature, day, settings,
            model_type=model_type,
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
