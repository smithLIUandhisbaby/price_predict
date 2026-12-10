# -*- coding: utf-8 -*-
"""精确 Theil-Sen + 点级 bootstrap 短期模型 — algorithm ID ``8``.

替代 ``IsotonicShortTermModel`` 的第二种短期映射（mapper=theil_bag）：
对池化窗口内全部 ``(short_feature, target_price)`` 点对拟合**全局稳健
直线**，预测日特征曲线逐点输出 ``alpha + beta * x``。与保序映射相比：

* 范围内不再分段，整条曲线是直线；
* 范围外按同一全局斜率自然延伸（不做 clip），消除"预测日 X 整体越界
  → 全部钳到边界值 → 直线输出"的退化；
* 斜率取全部点对斜率的中位数（精确 Theil-Sen），对离群点稳健；
* 点级 bootstrap（有放回重采样 B 轮，取系数均值）降低单次拟合方差。

只用 numpy，每次预测现场拟合，无离线训练产物；fit 的输入是 1-D 特征
曲线而非宽表特征矩阵。设计依据见 ``.trae/documents/
theil_bag短腿改造计划.md``。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.modeling.models.base import BaseModel


class TheilSenBagShortTermModel(BaseModel):
    """Robust linear short-term mapper: exact Theil-Sen + point-level bagging.

    Parameters
    ----------
    params : dict, optional
        Supported keys:

        * ``bag_rounds`` (int, default 30) — bootstrap rounds; ``0``
          disables bagging and uses the full-sample exact Theil-Sen;
        * ``bag_seed`` (int, default 20261021) — fixed RNG seed, making the
          fit bit-for-bit reproducible for the same input;
        * ``min_success_ratio`` (float, default 0.5) — fall back to the
          full-sample fit when fewer than ``ceil(ratio * rounds)`` rounds
          are usable.

    ``fit``/``predict`` accept 1-D arrays of curve points, or ``(n, 1)``
    matrices for parity with the BaseModel interface.
    """

    DEFAULT_BAG_ROUNDS = 30
    DEFAULT_BAG_SEED = 20261021
    DEFAULT_MIN_SUCCESS_RATIO = 0.5

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []
        self.alpha: Optional[float] = None
        self.beta: Optional[float] = None
        self.n_pairs = 0
        #: 成功参与聚合的 bootstrap 轮数；0 表示使用全样本精确 Theil-Sen
        self.bag_used = 0
        #: 因重采样后唯一 X < 2 被跳过的轮数
        self.bag_skipped = 0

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

    @staticmethod
    def _theil_exact(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """Exact Theil-Sen: median of all pairwise slopes, then median intercept.

        ``x``/``y`` 必须非空且唯一 X ≥ 2（调用方保证）；退化输入抛
        ``ValueError``，由池化层转 LGBM 兜底。
        """
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        m = np.triu(np.ones(dx.shape, dtype=bool), 1) & (dx != 0)
        if not m.any():
            raise ValueError("Theil-Sen 需要至少 2 个唯一 X 的有效点对")
        beta = float(np.median(dy[m] / dx[m]))
        alpha = float(np.median(y - beta * x))
        return alpha, beta

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit ``y = alpha + beta * x`` on (feature_curve, price_curve) pairs."""
        x = self._as_curve(X)
        y_arr = np.asarray(y, dtype=np.float64)
        if len(x) != len(y_arr):
            raise ValueError(f"X/y 长度不一致: {len(x)} != {len(y_arr)}")
        mask = ~(np.isnan(x) | np.isnan(y_arr))
        x = x[mask]
        y_arr = y_arr[mask]
        n_pairs = int(x.size)
        if n_pairs < 2 or np.unique(x).size < 2:
            raise ValueError(
                f"Theil-Sen 需要至少 2 个唯一 X 的有效点对（实际 {n_pairs} 点）"
            )
        self.n_pairs = n_pairs

        rounds = max(0, int(self._get_param("bag_rounds", self.DEFAULT_BAG_ROUNDS)))
        seed = int(self._get_param("bag_seed", self.DEFAULT_BAG_SEED))
        min_ratio = float(self._get_param(
            "min_success_ratio", self.DEFAULT_MIN_SUCCESS_RATIO))

        if rounds == 0:
            self.alpha, self.beta = self._theil_exact(x, y_arr)
            self.bag_used, self.bag_skipped = 0, 0
        else:
            # 点级有放回重采样（与实验口径一致）：每次 n 个点
            rng = np.random.RandomState(seed)
            alphas: List[float] = []
            betas: List[float] = []
            skipped = 0
            for _ in range(rounds):
                idx = rng.randint(0, n_pairs, n_pairs)
                xb, yb = x[idx], y_arr[idx]
                if np.unique(xb).size < 2:
                    skipped += 1
                    continue
                a, b = self._theil_exact(xb, yb)
                alphas.append(a)
                betas.append(b)
            needed = max(1, int(np.ceil(min_ratio * rounds)))
            if len(alphas) < needed:
                # 可用轮数不足：回退全样本精确 Theil-Sen
                self.alpha, self.beta = self._theil_exact(x, y_arr)
                self.bag_used = 0
            else:
                self.alpha = float(np.mean(alphas))
                self.beta = float(np.mean(betas))
                self.bag_used = len(alphas)
            self.bag_skipped = skipped

        if not (np.isfinite(self.alpha) and np.isfinite(self.beta)):
            raise ValueError("Theil-Sen 系数非有限")
        y_pred = self.alpha + self.beta * x
        self._loss_history = [(1, float(np.mean(np.abs(y_arr - y_pred))))]

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.alpha is None or self.beta is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        x = self._as_curve(X)
        return self.alpha + self.beta * x

    def get_loss_history(self) -> List[Tuple[int, float]]:
        return self._loss_history

    def get_mapper_info(self) -> Dict[str, float]:
        """诊断用摘要：系数与 bagging 轮数（predict 后可直接落日志）。"""
        return {
            "alpha": float(self.alpha) if self.alpha is not None else float("nan"),
            "beta": float(self.beta) if self.beta is not None else float("nan"),
            "n_pairs": self.n_pairs,
            "bag_used": self.bag_used,
            "bag_skipped": self.bag_skipped,
        }

    # save/load 不适用于运行时算法（无离线产物）。
