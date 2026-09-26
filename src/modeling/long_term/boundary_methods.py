# -*- coding: utf-8 -*-
"""Mathematical methods for mid/long-term boundary indicator prediction.

All methods operate pointwise on wide-format electricity curves.  The input
history DataFrame is expected to contain ``data_date`` plus the selected data
columns (24/48/96 columns depending on model cadence), sorted or unsorted.
Only historical rows supplied by the caller are used; callers are responsible
for ensuring the window is capped at the trigger date D.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.modeling.strategies.registry import (
    get_boundary_method,
    register_boundary_method,
)


@dataclass(frozen=True)
class BoundaryPrediction:
    """One computed boundary curve and the method that produced it."""

    curve: np.ndarray
    method_used: str


def _matrix(history_df: pd.DataFrame, data_cols: List[str]) -> np.ndarray:
    """Return history values as float matrix sorted by ``data_date`` ascending."""
    if history_df is None or history_df.empty:
        return np.empty((0, len(data_cols)), dtype=float)
    df = history_df.copy()
    if "data_date" in df.columns:
        df = df.sort_values("data_date")
    return df[data_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def _recent(history_df: pd.DataFrame, data_cols: List[str], n: int) -> np.ndarray:
    mat = _matrix(history_df, data_cols)
    if mat.size == 0:
        return mat
    return mat[-n:]


def fill_curve_nans(
    values: np.ndarray,
    history_matrix: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fill NaN points in a single curve.

    Order:
      1. horizontal forward fill,
      2. horizontal backward fill,
      3. historical same-point mean when *history_matrix* is provided.
    """
    curve = np.asarray(values, dtype=float).copy()
    if curve.ndim != 1:
        curve = curve.reshape(-1)
    if curve.size == 0:
        return curve

    s = pd.Series(curve, dtype="float64")
    s = s.ffill().bfill()
    curve = s.to_numpy(dtype=float)

    if np.isnan(curve).any() and history_matrix is not None:
        hist = np.asarray(history_matrix, dtype=float)
        if hist.ndim == 2 and hist.shape[1] == curve.shape[0]:
            means = np.nanmean(hist, axis=0)
            mask = np.isnan(curve)
            curve[mask] = means[mask]

    return curve


def _finalize(values: np.ndarray, hist: np.ndarray) -> Optional[np.ndarray]:
    curve = fill_curve_nans(values, hist)
    if curve.size == 0 or np.isnan(curve).all():
        return None
    if np.isnan(curve).any():
        return None
    return curve


def mean_last_n(
    history_df: pd.DataFrame,
    data_cols: List[str],
    n: int,
) -> Optional[np.ndarray]:
    """Pointwise mean of the latest *n* historical rows."""
    hist = _recent(history_df, data_cols, n)
    if hist.size == 0:
        return None
    return _finalize(np.nanmean(hist, axis=0), hist)


def weighted_mean3(
    history_df: pd.DataFrame,
    data_cols: List[str],
) -> Optional[np.ndarray]:
    """Weighted pointwise mean of D-1/D-2/D-3 using weights 0.5/0.3/0.2."""
    hist = _recent(history_df, data_cols, 3)
    if hist.shape[0] < 3:
        return None
    weights = np.array([0.2, 0.3, 0.5], dtype=float)  # oldest -> newest
    valid = ~np.isnan(hist)
    weighted = np.where(valid, hist * weights[:, None], 0.0)
    denom = np.where(valid, weights[:, None], 0.0).sum(axis=0)
    values = np.divide(
        weighted.sum(axis=0),
        denom,
        out=np.full(hist.shape[1], np.nan, dtype=float),
        where=denom != 0,
    )
    return _finalize(values, hist)


def median_last_n(
    history_df: pd.DataFrame,
    data_cols: List[str],
    n: int = 7,
) -> Optional[np.ndarray]:
    """Pointwise median of the latest *n* historical rows."""
    hist = _recent(history_df, data_cols, n)
    if hist.size == 0:
        return None
    return _finalize(np.nanmedian(hist, axis=0), hist)


def latest_available(
    history_df: pd.DataFrame,
    data_cols: List[str],
) -> Optional[np.ndarray]:
    """Latest available curve, after NaN filling."""
    hist = _recent(history_df, data_cols, 1)
    if hist.size == 0:
        return None
    full_hist = _matrix(history_df, data_cols)
    return _finalize(hist[-1], full_hist)


def same_weekday_mean(
    history_df: pd.DataFrame,
    target_date: str,
    data_cols: List[str],
    max_weeks: int = 4,
) -> Optional[np.ndarray]:
    """Pointwise mean of recent historical rows with target date's weekday."""
    if history_df is None or history_df.empty or "data_date" not in history_df.columns:
        return None
    df = history_df.copy()
    df["data_date"] = pd.to_datetime(df["data_date"])
    target_weekday = pd.to_datetime(target_date).weekday()
    candidates = df[df["data_date"].dt.weekday == target_weekday].sort_values("data_date")
    if candidates.empty:
        return None
    candidates = candidates.tail(max_weeks)
    hist = candidates[data_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return _finalize(np.nanmean(hist, axis=0), hist)


def _compute_primary(
    history_df: pd.DataFrame,
    target_date: str,
    data_cols: List[str],
    method: str,
) -> Tuple[Optional[np.ndarray], str]:
    method = (method or "").strip().lower()
    if not method or method == "unknown":
        return None, method or "unknown"
    try:
        fn = get_boundary_method(method)
    except Exception:
        return None, method
    curve = fn(history_df, target_date, data_cols)
    return curve, method


def _fallback_chain(fallback_method: str) -> List[str]:
    fallback_method = (fallback_method or "").strip().lower()
    if fallback_method == "same_weekday_or_mean7":
        return ["same_weekday", "mean7", "latest"]
    if fallback_method == "median7":
        return ["median7", "mean7", "latest"]
    if fallback_method == "mean7":
        return ["mean7", "latest"]
    if fallback_method == "mean3":
        return ["mean3", "latest"]
    if fallback_method:
        return [fallback_method, "latest"]
    return ["latest"]


def compute_boundary_curve(
    history_df: pd.DataFrame,
    target_date: str,
    data_cols: List[str],
    method: str,
    fallback_method: str,
    forward_day: int = 0,
) -> Optional[BoundaryPrediction]:
    """Compute one boundary curve using primary method and fallback chain.

    ``forward_day`` is accepted for future trend-style methods and to keep the
    orchestration signature explicit.  It is not used by the first-version
    mean/median methods.
    """
    del forward_day
    curve, used = _compute_primary(history_df, target_date, data_cols, method)
    if curve is not None:
        return BoundaryPrediction(curve=curve, method_used=used)

    for fallback in _fallback_chain(fallback_method):
        curve, used = _compute_primary(history_df, target_date, data_cols, fallback)
        if curve is not None:
            return BoundaryPrediction(curve=curve, method_used=used)
    return None


# ---------------------------------------------------------------------------
# Registry installation (called at import time, keeps dispatch config-driven)
# ---------------------------------------------------------------------------
def _install_boundary_methods() -> None:
    register_boundary_method("mean3", lambda h, t, c: mean_last_n(h, c, 3))
    register_boundary_method("mean7", lambda h, t, c: mean_last_n(h, c, 7))
    register_boundary_method("median7", lambda h, t, c: median_last_n(h, c, 7))
    register_boundary_method("weighted_mean3", lambda h, t, c: weighted_mean3(h, c))
    register_boundary_method("same_weekday", same_weekday_mean)
    register_boundary_method("latest", lambda h, t, c: latest_available(h, c))


_install_boundary_methods()
