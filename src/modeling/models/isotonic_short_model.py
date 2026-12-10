# -*- coding: utf-8 -*-
"""单变量保序回归短期模型 — algorithm ID ``7``.

数学层实现：拟合前三天池化的 (特征曲线, 价格曲线) 点对得到单调
映射，对预测日特征曲线输出价格估计。取数、质量校验与训练日回退在
``src/serving/fusion_predictor.py`` 编排，本类只承载纯数学。

设计要点（docs/浙江算法改造.md §2.1）：

* ``increasing=True`` —— 竞价空间 = 需通过竞价满足的剩余需求，越大
  边际机组越贵；与 experiment_local 验证代码一致；
* ``out_of_bounds="clip"`` —— 预测日特征超出训练范围时截断在边界
  价格上，突破行情由融合中的长期模型补偿。边界线性外推（按边缘带
  斜率延伸）经 17 天专项回放验证为净负向，已整体删除；
* 每次预测现场拟合（池化窗口的实际数据），无离线训练产物；fit 的
  输入是 1-D 特征曲线而非宽表特征矩阵。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.modeling.models.base import BaseModel


class IsotonicShortTermModel(BaseModel):
    """Isotonic short-term model on a single exogenous feature curve.

    Parameters
    ----------
    params : dict, optional
        Supported keys:

        * ``increasing`` (bool, default True) — monotone direction;
        * ``out_of_bounds`` (str, default "clip") — out-of-range rule.

    ``fit``/``predict`` accept 1-D arrays of curve points, or ``(n, 1)``
    matrices for parity with the BaseModel interface.
    """

    DEFAULT_INCREASING = True
    DEFAULT_OUT_OF_BOUNDS = "clip"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []

    def _get_param(self, key: str, default: Any) -> Any:
        val = self.params.get(key)
        return val if val is not None else default

    @staticmethod
    def _as_curve(X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=np.float64)
        if x.ndim == 2 and x.shape[1] == 1:
            x = x.ravel()
        if x.ndim != 1:
            raise ValueError(f"短期模型只接受单特征曲线, got shape {x.shape}")
        return x

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the isotonic mapping on (feature_curve, price_curve) pairs."""
        from sklearn.isotonic import IsotonicRegression

        x = self._as_curve(X)
        y_arr = np.asarray(y, dtype=np.float64)
        if len(x) != len(y_arr):
            raise ValueError(f"X/y 长度不一致: {len(x)} != {len(y_arr)}")
        mask = ~(np.isnan(x) | np.isnan(y_arr))
        n_pairs = int(mask.sum())
        if n_pairs == 0:
            raise ValueError("短期模型训练点对为空（前一日特征/价格曲线全缺失）")

        self.model = IsotonicRegression(
            increasing=bool(self._get_param("increasing", self.DEFAULT_INCREASING)),
            out_of_bounds=str(self._get_param("out_of_bounds", self.DEFAULT_OUT_OF_BOUNDS)),
        )
        self.model.fit(x[mask], y_arr[mask])
        y_pred = self.model.predict(x[mask])
        self._loss_history = [(1, float(np.mean(np.abs(y_arr[mask] - y_pred))))]

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        x = self._as_curve(X)
        return np.asarray(self.model.predict(x), dtype=np.float64)

    def get_loss_history(self) -> List[Tuple[int, float]]:
        return self._loss_history

    # save/load fall back to BaseModel default (joblib of self.model).
