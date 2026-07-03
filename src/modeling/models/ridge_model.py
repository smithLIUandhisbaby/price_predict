# -*- coding: utf-8 -*-
"""Ridge (L2-regularised) linear regression model.

Per ``docs/算法实现.md``, Ridge serves as the **linear time-series
baseline** in the Stacking ensemble — replacing SARIMAX from the original
design with a simpler closed-form solver.  It captures linear effects of
exogenous variables (load, PV, wind) and provides error patterns that
are largely orthogonal to the tree models (LightGBM, RandomForest),
making it a high-value stacking ingredient.

Ridge has a closed-form solution and does not iterate, so the loss
history is a **single point** ``(1, mse_on_train)`` — enough to keep the
``biz_price_model_training_loss_curve`` writer happy without inventing
fake epochs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.modeling.models.base import BaseModel


class RidgeModel(BaseModel):
    """Ridge regression with StandardScaler preprocessing.

    Parameters
    ----------
    params : dict, optional
        Supported keys:

        * ``alpha`` (float, default 10.0) — L2 regularisation strength.
          The default follows ``docs/算法实现.md`` §三.一.

    Notes
    -----
    Like :class:`LassoModel`, persistence stores a ``(model, scaler)``
    tuple — both are needed at predict time and joblib-pickling the
    estimator alone would silently break inference.
    """

    DEFAULT_ALPHA = 10.0

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []
        self._scaler: Optional[StandardScaler] = None

    def _get_param(self, key: str, default: Any) -> Any:
        val = self.params.get(key)
        return val if val is not None else default

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train Ridge in one shot (closed-form solver)."""
        self._loss_history = []
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        alpha = float(self._get_param("alpha", self.DEFAULT_ALPHA))
        self.model = Ridge(alpha=alpha, random_state=42)
        self.model.fit(X_scaled, y)

        # Single-point "loss curve" so the writer schema stays consistent
        # with iterative models like Lasso / LightGBM.
        y_pred = self.model.predict(X_scaled)
        mse = mean_squared_error(y, y_pred)
        self._loss_history.append((1, float(mse)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        if self._scaler is None:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        X_scaled = self._scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_loss_history(self) -> List[Tuple[int, float]]:
        return self._loss_history

    def save(self, path: str) -> None:
        import joblib

        joblib.dump((self.model, self._scaler), path)

    def load(self, path: str) -> None:
        import joblib

        self.model, self._scaler = joblib.load(path)
