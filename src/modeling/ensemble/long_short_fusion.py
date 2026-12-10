# -*- coding: utf-8 -*-
"""长短期融合 — algorithm ID ``-1``（运行时算法）。

组合逻辑（docs/浙江算法改造.md §2.3，对齐 experiment_local 验证）::

    y(t) = w_short·y_short(t) + w_long·y_long(t)
    w ∝ 1/(e + eps)        # 逆误差加权, e = 最近 K 天 MAE
    w_short + w_long = 1   # 全天一套权重

本模块只承载纯数学；数据装配与逐日回测在
``src/serving/fusion_predictor.py`` 与 ``src/modeling/ensemble/backtest.py``。
``LongShortFusionModel`` 是注册表入口（``create_model(-1)``），不实现
离线 fit/predict —— 两支均在预测现场拟合：短期保序模型用前一日数据，
长期腿为 lag 特征 LGBM 每日重训
（``src/modeling/ensemble/runtime_long_model.py``，v2）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.modeling.models.base import BaseModel


#: 短期腿映射器：保序回归（clip），生产默认。
SHORT_MAPPER_ISOTONIC = "isotonic"
#: 短期腿映射器：精确 Theil-Sen + 点级 bootstrap（全局稳健直线）。
SHORT_MAPPER_THEIL_BAG = "theil_bag"
SHORT_MAPPERS = (SHORT_MAPPER_ISOTONIC, SHORT_MAPPER_THEIL_BAG)


def resolve_short_mapper(
    settings: Dict[str, Any],
    model_type: Optional[str],
) -> str:
    """按 ``biz_price_model.type`` 解析短期腿 mapper。

    优先 ``short_mapper_by_type``（如 ``{"day": "theil_bag"}``），未命中
    回退 ``short_mapper``（缺省 ``isotonic``）。非法值抛 ``ValueError``。
    算法 7 与 -1 共用本函数，保证同一模型类型下所有短腿语义一致。
    """
    default = str(settings.get("short_mapper") or SHORT_MAPPER_ISOTONIC)
    by_type = settings.get("short_mapper_by_type") or {}
    mapper = str(by_type.get(str(model_type or ""), default))
    if mapper not in SHORT_MAPPERS:
        raise ValueError(
            f"未知的短期腿 mapper {mapper!r}（可选: {', '.join(SHORT_MAPPERS)}）"
        )
    return mapper


def validate_fusion_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Validate ``[long_short_fusion]`` settings; raise ValueError when unusable.

    算法 7/-1 的统一前置校验（predict/train 均调用）：配置段缺失、
    未启用或 short_feature 为空时明确报错，不提供跨省默认值。mapper
    取值同样在此 fail-fast（配置层已校验，这里覆盖直接传入 dict 的调用）。
    """
    if not settings:
        raise ValueError(
            "长短期融合配置缺失：active 省份配置（config/provinces/<active>.ini）"
            "无 [long_short_fusion] 段，无法使用算法 7/-1"
            "（见 docs/浙江算法改造.md §4）"
        )
    if not bool(settings.get("enabled", False)):
        raise ValueError("长短期融合未启用：[long_short_fusion] enabled 不为 true")
    if not str(settings.get("short_feature") or "").strip():
        raise ValueError(
            "长短期融合配置不完整：[long_short_fusion] short_feature 为空"
        )
    by_type = settings.get("short_mapper_by_type") or {}
    if not isinstance(by_type, dict):
        raise ValueError(
            "[long_short_fusion] short_mapper_by_type 应为 dict"
            "（type -> mapper）"
        )
    resolve_short_mapper(settings, None)
    for model_type, mapper in by_type.items():
        if str(mapper) not in SHORT_MAPPERS:
            raise ValueError(
                f"[long_short_fusion] short_mapper_by_type[{model_type!r}] "
                f"非法值 {mapper!r}（可选: {', '.join(SHORT_MAPPERS)}）"
            )
    return settings


def inverse_error_weights(
    e_short: Optional[float],
    e_long: Optional[float],
    eps: float = 0.01,
    floor: float = 0.0,
    cap: float = 1.0,
) -> Tuple[float, float]:
    """Inverse-error weights ``(w_short, w_long)``.

    * 任一侧误差不可得（None）→ 等权（上线首日 / 回测无有效日）；
    * ``floor``/``cap`` 限定短期权重范围（默认 0/1 即关闭）。
    """
    if e_short is None or e_long is None:
        return (0.5, 0.5)
    w_s = 1.0 / (float(e_short) + eps)
    w_l = 1.0 / (float(e_long) + eps)
    total = w_s + w_l
    w_s = w_s / total
    w_s = min(max(w_s, floor), cap)
    return (w_s, 1.0 - w_s)


def fuse_curves(
    y_short: np.ndarray,
    y_long: np.ndarray,
    w_short: float,
) -> np.ndarray:
    """Convex combination of the two 96-point curves."""
    y_short = np.asarray(y_short, dtype=np.float64)
    y_long = np.asarray(y_long, dtype=np.float64)
    return w_short * y_short + (1.0 - w_short) * y_long


def residual_interval(
    y_fused: np.ndarray,
    residuals: np.ndarray,
    q_low: float = 0.05,
    q_high: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Residual-quantile interval ``(lower, upper)`` around *y_fused*.

    *residuals* 为逐日模拟融合预测的 ``y_true − y_fused``（拼接）。残差
    不足时退化为 zero-width 区间（lower = upper = point），由调用方
    WARNING。保证 lower ≤ point ≤ upper。
    """
    y_fused = np.asarray(y_fused, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    residuals = residuals[~np.isnan(residuals)]
    if len(residuals) == 0:
        return y_fused.copy(), y_fused.copy()
    lo = float(np.quantile(residuals, q_low))
    hi = float(np.quantile(residuals, q_high))
    lower = np.minimum(y_fused + lo, y_fused)
    upper = np.maximum(y_fused + hi, y_fused)
    return lower, upper


class LongShortFusionModel(BaseModel):
    """Registry entry for the runtime long-short fusion (algorithm -1).

    Parameters
    ----------
    params : dict, optional
        * ``error_eps`` (float, default 0.01)
        * ``short_weight_floor`` / ``short_weight_cap`` (float, 0.0 / 1.0)
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []

    def _get_param(self, key: str, default: Any) -> Any:
        val = self.params.get(key)
        return val if val is not None else default

    # -- BaseModel 接口：运行时算法，无离线训练/推理 ------------------

    def fit(self, X, y) -> None:
        raise RuntimeError(
            "长短期融合为运行时算法，无离线训练："
            "预测请执行 predict.py --algorithm -1"
            "（现场拟合保序短期模型，长期腿为每日重训的运行时 LGBM）"
        )

    def predict(self, X):
        raise RuntimeError(
            "长短期融合无独立 predict：请使用 predict.py --algorithm -1 "
            "（运行时现场拟合短期模型并与长期模型加权融合）"
        )

    def get_loss_history(self) -> List[Tuple[int, float]]:
        return self._loss_history

    # -- 运行时组合接口（fusion_predictor 调用） ----------------------

    def combine(
        self,
        y_short: np.ndarray,
        y_long: np.ndarray,
        e_short: Optional[float],
        e_long: Optional[float],
    ) -> Tuple[np.ndarray, float, float]:
        """Fuse the two curves; returns ``(y_fused, w_short, w_long)``."""
        eps = float(self._get_param("error_eps", 0.01))
        floor = float(self._get_param("short_weight_floor", 0.0))
        cap = float(self._get_param("short_weight_cap", 1.0))
        w_s, w_l = inverse_error_weights(e_short, e_long, eps, floor, cap)
        return fuse_curves(y_short, y_long, w_s), w_s, w_l

    def interval(
        self,
        y_fused: np.ndarray,
        residuals: np.ndarray,
        q_low: float = 0.05,
        q_high: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Residual-quantile interval around *y_fused*."""
        return residual_interval(y_fused, residuals, q_low, q_high)
