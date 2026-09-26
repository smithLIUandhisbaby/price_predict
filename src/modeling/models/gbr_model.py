# -*- coding: utf-8 -*-
"""Gradient Boosting Regressor model.

GBR is a tree-based ensemble that builds trees sequentially, each one
correcting the residual errors of the previous ones.  It captures
non-linear feature interactions and is scale-invariant (no StandardScaler
needed).

Loss curve is a **single-point** in-sample MSE — GBR does not expose a
natural per-iteration loss, so we record the final training error.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

from src.modeling.models.base import BaseModel

# sklearn 1.0 renamed loss="ls" to "squared_error"; 1.2 removed the old
# alias.  Production (datang) runs 0.x while dev runs 1.3 — pick by version.
_GBR_SQUARED_LOSS = (
    "squared_error" if int(sklearn.__version__.split(".")[0]) >= 1 else "ls"
)


class GBRModel(BaseModel):
    """Gradient Boosting Regressor with single-point in-sample loss curve.

    Parameters
    ----------
    params : dict, optional
        Supported keys (defaults):

        * ``n_estimators``  (int, default 200)
        * ``max_depth``     (int, default 6)
        * ``learning_rate`` (float, default 0.05)
    """

    DEFAULT_N_ESTIMATORS = 200
    DEFAULT_MAX_DEPTH = 6
    DEFAULT_LEARNING_RATE = 0.05

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []

    def _get_param(self, key: str, default: Any) -> Any:
        val = self.params.get(key)
        return val if val is not None else default

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train GBR with squared_error loss (point prediction)."""
        self._loss_history = []

        n_estimators = int(self._get_param("n_estimators", self.DEFAULT_N_ESTIMATORS))
        max_depth = int(self._get_param("max_depth", self.DEFAULT_MAX_DEPTH))
        learning_rate = float(self._get_param("learning_rate", self.DEFAULT_LEARNING_RATE))

        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            loss=_GBR_SQUARED_LOSS,
            random_state=42,
        )
        self.model.fit(X, y)

        y_pred = self.model.predict(X)
        self._loss_history.append((1, float(mean_squared_error(y, y_pred))))

    def fit_quantile(self, X: np.ndarray, y: np.ndarray, quantile: float) -> None:
        """Train GBR with quantile loss for a specific quantile."""
        self._loss_history = []

        n_estimators = int(self._get_param("n_estimators", self.DEFAULT_N_ESTIMATORS))
        max_depth = int(self._get_param("max_depth", self.DEFAULT_MAX_DEPTH))
        learning_rate = float(self._get_param("learning_rate", self.DEFAULT_LEARNING_RATE))

        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            loss="quantile",
            alpha=quantile,
            random_state=42,
        )
        self.model.fit(X, y)

        y_pred = self.model.predict(X)
        self._loss_history.append((1, float(mean_squared_error(y, y_pred))))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self.model.predict(X)

    def get_loss_history(self) -> List[Tuple[int, float]]:
        return self._loss_history

    # save/load fall back to BaseModel default (joblib of self.model).