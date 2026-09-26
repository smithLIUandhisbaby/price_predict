# -*- coding: utf-8 -*-
"""长短期融合的逐日误差回测（纯逻辑，无 DB 依赖）。

对预测日 D_p 之前的日子逐日"重演"两模型，输出：

1. 最近 K 天两模型各自的 MAE → 对 D_p 生效的逆误差权重；
2. 逐日在线融合预测的残差 → 置信区间宽度。

**在线权重**：第 i 天的融合权重只用该天之前已模拟的最近 K 个有效日
计算，与 experiment_local 验证代码的流式结构一致；因此为得到最近
K 天的"诚实"残差需要模拟约 2K 天。

**样本外性**：两支均为运行时模型——短期腿当日拟合、长期腿（v2）
训练截止 D-1——每个回测日天然样本外，无需离线模型的 in-sample
守卫（v1 遗留的 ``long_in_sample``/``min_oos_days`` 已随 v2 移除）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from src.common.logging import get_logger
from src.modeling.ensemble.long_short_fusion import (
    fuse_curves,
    inverse_error_weights,
)

logger = get_logger("fusion_backtest")


@dataclass
class DayPrediction:
    """单个回测日的两模型输出（由调用方 simulator 装配）。"""

    date: str
    y_true: np.ndarray
    y_short: Optional[np.ndarray] = None
    y_long: Optional[np.ndarray] = None
    #: 模拟过程中写入：该日在线权重与融合输出（供残差与日志）
    w_short_used: Optional[float] = None
    fused: Optional[np.ndarray] = None


#: 单日模拟函数：date -> DayPrediction（数据缺失返回 None）
DaySimulator = Callable[[str], Optional[DayPrediction]]


@dataclass
class BacktestResult:
    """回测输出。"""

    #: 对 D_p 生效的 (w_short, w_long)
    weights: Tuple[float, float]
    #: 最近 K 天在线融合残差（拼接，可能为空数组）
    residuals: np.ndarray
    n_residual_days: int
    #: 最终权重退化为等权（某一支误差不可得 / 无有效回测日）
    degraded_equal_weights: bool = False
    #: 最终权重对应的合并 MAE（等权时为 None）
    e_short: Optional[float] = None
    e_long: Optional[float] = None
    #: 有效模拟日（含在线权重与融合输出，供诊断）
    records: List[DayPrediction] = field(default_factory=list)


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def _weights_from_records(
    records: Sequence[DayPrediction],
    eps: float,
    floor: float,
    cap: float,
) -> Tuple[Tuple[float, float], bool, Optional[float], Optional[float]]:
    """Compute inverse-error weights from the most recent records.

    e_short / e_long 分别用最近记录中含对应输出的日子；两支均为
    运行时模型，天然样本外。任一侧不可得 → 等权（此时两个误差
    返回 None）。
    """
    short_errs = [
        _mae(r.y_true, r.y_short) for r in records
        if r.y_short is not None
    ]
    long_errs = [
        _mae(r.y_true, r.y_long) for r in records
        if r.y_long is not None
    ]
    if not short_errs or not long_errs:
        return (0.5, 0.5), True, None, None
    e_short = float(np.mean(short_errs))
    e_long = float(np.mean(long_errs))
    return (
        inverse_error_weights(e_short, e_long, eps, floor, cap),
        False,
        e_short,
        e_long,
    )


def _day_fusion(
    rec: DayPrediction,
    w_short: float,
) -> np.ndarray:
    """单日融合输出：两模型都在则加权，否则退化为可用的一支。"""
    if rec.y_short is not None and rec.y_long is not None:
        return fuse_curves(rec.y_short, rec.y_long, w_short)
    if rec.y_short is not None:
        return np.asarray(rec.y_short, dtype=np.float64)
    if rec.y_long is not None:
        return np.asarray(rec.y_long, dtype=np.float64)
    raise ValueError(f"回测日 {rec.date} 两模型输出均缺失")


def simulate_fusion_backtest(
    backtest_days: Sequence[str],
    simulate_day: DaySimulator,
    k: int,
    eps: float = 0.01,
    floor: float = 0.0,
    cap: float = 1.0,
) -> BacktestResult:
    """Run the day-by-day online fusion simulation.

    Parameters
    ----------
    backtest_days : 逐日列表，时间升序，建议为 D_p 之前约 2K 天；
        不足时自然退化（更少的有效日）。
    simulate_day : 装配单个回测日的两模型输出；数据缺失返回 None
        （该日被跳过，不进入权重与残差）。
    k : 逆误差窗口天数。
    """
    k = max(1, int(k))
    records: List[DayPrediction] = []

    for day in backtest_days:
        rec = simulate_day(day)
        if rec is None or rec.y_true is None or len(rec.y_true) == 0:
            continue
        if np.isnan(np.asarray(rec.y_true, dtype=np.float64)).any():
            continue
        if not records:
            (w_s, w_l), degraded, _, _ = (0.5, 0.5), True, None, None
        else:
            (w_s, w_l), degraded, _, _ = _weights_from_records(
                records[-k:], eps, floor, cap,
            )
        rec.w_short_used = w_s
        rec.fused = _day_fusion(rec, w_s)
        records.append(rec)

    residuals: List[np.ndarray] = []
    for rec in records[-k:]:
        residuals.append(
            np.asarray(rec.y_true, dtype=np.float64)
            - np.asarray(rec.fused, dtype=np.float64)
        )

    if not records:
        return BacktestResult(
            weights=(0.5, 0.5),
            residuals=np.array([], dtype=np.float64),
            n_residual_days=0,
            degraded_equal_weights=True,
            records=records,
        )

    (w_s, w_l), degraded, e_short, e_long = _weights_from_records(
        records[-k:], eps, floor, cap,
    )
    resid = (
        np.concatenate(residuals) if residuals else np.array([], dtype=np.float64)
    )
    return BacktestResult(
        weights=(w_s, w_l),
        residuals=resid,
        n_residual_days=len(residuals),
        degraded_equal_weights=degraded,
        e_short=e_short,
        e_long=e_long,
        records=records,
    )
