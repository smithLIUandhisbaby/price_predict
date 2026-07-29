# -*- coding: utf-8 -*-
"""Abstract base class for all prediction models in the system.

Every model (Lasso, Ridge, XGBoost, LightGBM, ARIMA, ...) must
implement this interface so the training orchestrator can treat them
uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple


class BaseModel(ABC):
    """Abstract base for all electricity price prediction models."""

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        self.params = params or {}
        self.model: Any = None

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(self, X, y) -> None:
        """Train the model on *X* (features) and *y* (target).

        Implementations must populate ``self.model`` and
        ``self._loss_history`` (a list of ``(epoch_val, loss_val)``
        tuples) during this call.
        """

    @abstractmethod
    def predict(self, X):
        """Generate predictions for *X*.

        Returns
        -------
        numpy.ndarray
            Predicted values with the same length as *X*.
        """

    def fit_quantile(self, X, y, quantile: float) -> None:
        """Train for a specific quantile. Default: fall back to fit()."""
        self.fit(X, y)

    @abstractmethod
    def get_loss_history(self) -> List[Tuple[int, float]]:
        """Return per-iteration loss records collected during :meth:`fit`.

        Returns
        -------
        list of (epoch_val, loss_val)
            Each tuple maps one training iteration to its loss value.
        """

    # ------------------------------------------------------------------
    # Persistence (default: joblib)
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist ``self.model`` to disk via joblib."""
        import joblib

        joblib.dump(self.model, path)

    def load(self, path: str) -> None:
        """Load a previously persisted model from disk."""
        import joblib

        self.model = joblib.load(path)
