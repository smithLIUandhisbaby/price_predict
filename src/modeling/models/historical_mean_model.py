# -*- coding: utf-8 -*-
"""Historical-mean time-series baseline.

Per ``docs/算法实现.md`` §三.一, this is the **时序基准模型** — the
simplest possible baseline ("predict the average of the same time slot
from the training history"). It exists for two reasons:

1. As a sanity check on whether the more complex models are doing any
   real work.  If LightGBM's accuracy is barely above this baseline,
   something is wrong with feature engineering — not with LightGBM.
2. As one of Stacking's base learners.  Its error pattern is
   structurally different from the other models (it only encodes
   time-of-day seasonality, no feature interactions), which gives
   Stacking another orthogonal signal to combine.

**Important limitation**: HistoricalMean ignores ``X``.  It only looks
at where each sample sits in the time-of-day cycle, computed from the
sample's position in the training array.  Two assumptions are needed
for this to work in our wide-format pipeline:

* Training data is **chronologically sorted** — yes, ``_build_datasets``
  emits samples in ``(data_date, time_slot)`` order so the assumption
  holds for the trainer.
* ``n_slots_per_day`` is known.  It's read from ``params["n_slots"]``;
  if absent we infer it from the constraint that ``len(y)`` should be
  divisible by a reasonable slot count (24/48/96) and take the largest
  divisor.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import mean_squared_error

from src.modeling.models.base import BaseModel


_VALID_SLOT_COUNTS: Tuple[int, ...] = (96, 48, 24)


class HistoricalMeanModel(BaseModel):
    """Predict the per-slot mean from the training history.

    Parameters
    ----------
    params : dict, optional
        Supported keys:

        * ``n_slots`` (int) — slots per day (24/48/96).  Inferred if absent.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params)
        self._loss_history: List[Tuple[int, float]] = []
        self._mean_by_slot: Optional[np.ndarray] = None
        self._n_slots: Optional[int] = None

    def _get_param(self, key: str, default: Any) -> Any:
        val = self.params.get(key)
        return val if val is not None else default

    @staticmethod
    def _infer_slot_count(n: int) -> int:
        """Pick the largest slot count from {96,48,24} that divides *n*."""
        for s in _VALID_SLOT_COUNTS:
            if n % s == 0:
                return s
        # Fallback: assume 96 even if it doesn't divide evenly; the
        # remainder rows will be folded modulo into the last slot.
        return 96

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Compute the per-slot mean over the training history."""
        self._loss_history = []

        n = len(y)
        n_slots = self._get_param("n_slots", None)
        if n_slots is None:
            n_slots = self._infer_slot_count(n)
        n_slots = int(n_slots)
        if n_slots <= 0:
            raise ValueError(f"n_slots must be positive, got {n_slots}")
        self._n_slots = n_slots

        # Bucket every sample by its position-modulo-n_slots and average.
        # This works whether or not n is an exact multiple of n_slots —
        # ragged trailing partial-days simply contribute fewer samples to
        # those slots.
        sums = np.zeros(n_slots, dtype=np.float64)
        counts = np.zeros(n_slots, dtype=np.int64)
        for i, val in enumerate(np.asarray(y, dtype=np.float64)):
            slot = i % n_slots
            sums[slot] += val
            counts[slot] += 1
        # Avoid divide-by-zero — replace empty slots with the global mean
        empty = counts == 0
        if empty.any():
            global_mean = float(np.mean(y)) if n > 0 else 0.0
            sums[empty] = global_mean
            counts[empty] = 1
        self._mean_by_slot = sums / counts

        # Single in-sample MSE so the loss-curve writer has something
        # comparable to record alongside the other base models.
        y_pred = self.predict(X)
        self._loss_history.append((1, float(mean_squared_error(y, y_pred))))

        # `self.model` doubles as a "fitted" sentinel for predict().
        self.model = self._mean_by_slot

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._mean_by_slot is None or self._n_slots is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        n = len(X)
        idx = np.arange(n) % self._n_slots
        return self._mean_by_slot[idx]

    def get_loss_history(self) -> List[Tuple[int, float]]:
        return self._loss_history

    def save(self, path: str) -> None:
        import joblib

        joblib.dump(
            {"mean_by_slot": self._mean_by_slot, "n_slots": self._n_slots},
            path,
        )

    def load(self, path: str) -> None:
        import joblib

        state = joblib.load(path)
        self._mean_by_slot = state["mean_by_slot"]
        self._n_slots = state["n_slots"]
        self.model = self._mean_by_slot
