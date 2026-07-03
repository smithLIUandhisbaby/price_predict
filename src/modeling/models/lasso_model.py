# -*- coding: utf-8 -*-
"""Lasso (L1-regularised) linear regression model for electricity price prediction.

Uses ``sklearn.linear_model.Lasso`` with ``warm_start=True`` and
incrementally increasing ``max_iter`` to produce a per-iteration loss
curve suitable for logging into ``biz_price_model_training_loss_curve``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.modeling.models.base import BaseModel


class LassoModel(BaseModel):
    """Lasso regression model with iterative loss tracking.

    Parameters
    ----------
    params : dict, optional
        Supported keys:

        * ``alpha`` (float, default 0.01) — L1 regularisation strength.
        * ``max_iter`` (int, default 200) — final max_iter for convergence.
        * ``iter_step`` (int, default 10) — how many iterations to add
          per "epoch" of the loss curve.
    """

    DEFAULT_ALPHA = 0.01
    DEFAULT_MAX_ITER = 200
    DEFAULT_ITER_STEP = 10

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []
        self._scaler: Optional[StandardScaler] = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_param(self, key: str, default: Any) -> Any:
        val = self.params.get(key)
        return val if val is not None else default

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train Lasso with incremental ``max_iter``, recording loss at
        each step."""
        self._loss_history = []

        # Standardise features
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        alpha = float(self._get_param("alpha", self.DEFAULT_ALPHA))
        max_iter = int(self._get_param("max_iter", self.DEFAULT_MAX_ITER))
        iter_step = int(self._get_param("iter_step", self.DEFAULT_ITER_STEP))

        self.model = Lasso(alpha=alpha, warm_start=True, max_iter=1, random_state=42)

        epoch = 1
        current_max_iter = iter_step
        while current_max_iter <= max_iter:
            self.model.max_iter = current_max_iter
            self.model.fit(X_scaled, y)
            y_pred = self.model.predict(X_scaled)
            mse = mean_squared_error(y, y_pred)
            self._loss_history.append((epoch, float(mse)))
            epoch += 1
            current_max_iter += iter_step

        # Final fit with full max_iter to converge
        self.model.max_iter = max_iter
        self.model.fit(X_scaled, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the trained Lasso model."""
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        if self._scaler is None:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        X_scaled = self._scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_loss_history(self) -> List[Tuple[int, float]]:
        """Return list of ``(epoch_val, loss_val)`` tuples."""
        return self._loss_history

    def save(self, path: str) -> None:
        """Persist both the Lasso estimator and the scaler to disk."""
        import joblib

        joblib.dump((self.model, self._scaler), path)

    def load(self, path: str) -> None:
        """Load a previously persisted Lasso model and scaler from disk."""
        import joblib

        self.model, self._scaler = joblib.load(path)
