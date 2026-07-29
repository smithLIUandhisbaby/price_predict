# -*- coding: utf-8 -*-
"""Random-forest regression model.

Per ``docs/算法实现.md`` §三.一, RandomForest acts as the **Bagging
counter-weight** to LightGBM in the Stacking ensemble.  Trees grown on
bootstrap samples produce errors that are de-correlated from gradient-
boosting trees, which is exactly the diversity Stacking trades on.

Loss curve is a **single-point** OOB MSE (bagging has no natural
iteration so we don't fabricate one).  ``oob_score=True`` adds modest
overhead but gives us a real out-of-bag error number to log.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from src.modeling.models.base import BaseModel


class RandomForestModel(BaseModel):
    """Random-forest regressor.

    Parameters
    ----------
    params : dict, optional
        Supported keys (defaults follow ``docs/算法实现.md``):

        * ``n_estimators`` (int, default 100)
        * ``max_depth``    (int, default 8)
        * ``n_jobs``       (int, default -1)  — all cores.
    """

    DEFAULT_N_ESTIMATORS = 100
    DEFAULT_MAX_DEPTH = 8

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []

    def _get_param(self, key: str, default: Any) -> Any:
        val = self.params.get(key)
        return val if val is not None else default

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._loss_history = []

        n_estimators = int(self._get_param("n_estimators", self.DEFAULT_N_ESTIMATORS))
        max_depth = int(self._get_param("max_depth", self.DEFAULT_MAX_DEPTH))
        n_jobs = int(self._get_param("n_jobs", -1))

        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=n_jobs,
            oob_score=True,
            random_state=42,
        )
        self.model.fit(X, y)

        # Use OOB predictions for an unbiased loss number.  Fall back to
        # in-sample MSE for very small datasets where OOB is undefined
        # (sklearn fills `oob_prediction_` with NaN for samples that
        # never landed out-of-bag).
        oob_pred = getattr(self.model, "oob_prediction_", None)
        if oob_pred is not None:
            mask = ~np.isnan(oob_pred)
            if mask.sum() >= 2:
                mse = mean_squared_error(y[mask], oob_pred[mask])
                self._loss_history.append((1, float(mse)))
                return

        # Fallback
        y_pred = self.model.predict(X)
        self._loss_history.append((1, float(mean_squared_error(y, y_pred))))

    def fit_quantile(self, X: np.ndarray, y: np.ndarray, quantile: float) -> None:
        self._loss_history = []
        n_estimators = int(self._get_param("n_estimators", self.DEFAULT_N_ESTIMATORS))
        max_depth = int(self._get_param("max_depth", self.DEFAULT_MAX_DEPTH))
        n_jobs = int(self._get_param("n_jobs", -1))

        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=n_jobs,
            random_state=42,
        )
        self.model.fit(X, y)
        self._quantile = quantile

        from sklearn.metrics import mean_squared_error
        y_pred = self.predict(X)
        mse = mean_squared_error(y, y_pred)
        self._loss_history.append((1, float(mse)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        if hasattr(self, '_quantile') and self._quantile is not None:
            trees_pred = np.array([t.predict(X) for t in self.model.estimators_])
            return np.quantile(trees_pred, self._quantile, axis=0)
        return self.model.predict(X)

    def get_loss_history(self) -> List[Tuple[int, float]]:
        return self._loss_history

    # save/load fall back to BaseModel default (joblib of self.model).
