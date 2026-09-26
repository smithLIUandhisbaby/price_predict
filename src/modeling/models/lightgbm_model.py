# -*- coding: utf-8 -*-
"""LightGBM gradient-boosting model.

Per ``docs/算法实现.md`` §三.一, LightGBM is the **梯度提升树主力**
among the standalone offline models — it captures non-linear feature
interactions and threshold effects (e.g. load → price) that the linear
models can't.  It is also the model behind ``predict_long.py`` (D+2~D+7
default) and the lag-feature runtime leg of the long-short fusion (v2).

For loss-curve tracking we exploit LGBM's ``init_model`` keyword: we
train in N segments, each with one more booster than the previous, and
record the in-sample MSE after each segment.  This produces a Lasso-like
``[(epoch, mse), ...]`` series that fits the
``biz_price_model_training_loss_curve`` schema without inventing
synthetic epochs.

No StandardScaler is used — tree models are scale-invariant and the
extra preprocessing would only hurt persistence.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import mean_squared_error

from src.modeling.models.base import BaseModel


class LightGBMModel(BaseModel):
    """LightGBM regressor with segmented in-sample loss curve.

    Parameters
    ----------
    params : dict, optional
        Supported keys (defaults follow ``docs/算法实现.md``):

        * ``n_estimators`` (int, default 200) — total number of trees.
        * ``max_depth``    (int, default 6)   — max tree depth.
        * ``learning_rate``(float, default 0.05)
        * ``num_leaves``   (int, default 31)  — sklearn-LGBM 0.24 default.
        * ``iter_step``    (int, default 20)  — trees added per loss-curve
          epoch (granularity of the curve).
    """

    DEFAULT_N_ESTIMATORS = 200
    DEFAULT_MAX_DEPTH = 6
    DEFAULT_LEARNING_RATE = 0.05
    DEFAULT_NUM_LEAVES = 31
    DEFAULT_ITER_STEP = 20

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []

    def _get_param(self, key: str, default: Any) -> Any:
        val = self.params.get(key)
        return val if val is not None else default

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train LightGBM in segments to produce a per-segment loss curve."""
        # Local import — keeps `import src.modeling.models` cheap when
        # only Lasso/Ridge are needed (LightGBM is a heavy dep).
        from lightgbm import LGBMRegressor

        self._loss_history = []

        n_estimators = int(self._get_param("n_estimators", self.DEFAULT_N_ESTIMATORS))
        max_depth = int(self._get_param("max_depth", self.DEFAULT_MAX_DEPTH))
        learning_rate = float(self._get_param("learning_rate", self.DEFAULT_LEARNING_RATE))
        num_leaves = int(self._get_param("num_leaves", self.DEFAULT_NUM_LEAVES))
        iter_step = max(1, int(self._get_param("iter_step", self.DEFAULT_ITER_STEP)))

        # Train one full booster but record intermediate snapshots by
        # iteratively predicting with `num_iteration=k` after the model
        # is fit.  This is cheaper than re-training from `init_model`
        # and matches the in-sample loss curve at each truncation.
        self.model = LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(X, y)

        booster = self.model.booster_
        epoch = 1
        for k in range(iter_step, n_estimators + 1, iter_step):
            y_pred = booster.predict(X, num_iteration=k)
            mse = mean_squared_error(y, y_pred)
            self._loss_history.append((epoch, float(mse)))
            epoch += 1

        # Ensure at least one point even if iter_step > n_estimators
        if not self._loss_history:
            y_pred = self.model.predict(X)
            self._loss_history.append((1, float(mean_squared_error(y, y_pred))))

    def fit_quantile(self, X: np.ndarray, y: np.ndarray, quantile: float) -> None:
        from lightgbm import LGBMRegressor
        self._loss_history = []
        n_estimators = int(self._get_param("n_estimators", self.DEFAULT_N_ESTIMATORS))
        max_depth = int(self._get_param("max_depth", self.DEFAULT_MAX_DEPTH))
        learning_rate = float(self._get_param("learning_rate", self.DEFAULT_LEARNING_RATE))
        num_leaves = int(self._get_param("num_leaves", self.DEFAULT_NUM_LEAVES))

        self.model = LGBMRegressor(
            objective='quantile',
            alpha=quantile,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(X, y)
        from sklearn.metrics import mean_squared_error
        y_pred = self.model.predict(X)
        mse = mean_squared_error(y, y_pred)
        self._loss_history.append((1, float(mse)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self.model.predict(X)

    def get_loss_history(self) -> List[Tuple[int, float]]:
        return self._loss_history

    # save/load fall back to BaseModel default (joblib of self.model).
