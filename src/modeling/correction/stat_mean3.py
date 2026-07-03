# -*- coding: utf-8 -*-
"""
stat_mean3 boundary-correction algorithm.

Pure-numpy implementation — no DB, no logging side-effects.  Callers
(see :mod:`src.modeling.correction.runner`) handle data loading and
persistence.

Algorithm
---------
For each time slot *t* on prediction day ``D``:

    correction(t) = mean_{k in available_history}(actual_{D-k}(t) - forecast_{D-k}(t))
    corrected(t)  = forecast_D(t) + correction(t)

Where ``available_history`` is the subset of ``{1, 2, 3}`` for which we
have both a forecast row and an actual row, AND both values are
non-NaN at slot *t*.  Per-slot — a NaN at one slot for one day does
not invalidate other slots / other days.

Edge cases
~~~~~~~~~~
- **No usable history at slot t** — the corrected value falls back to
  ``forecast_D(t)`` unchanged.  No fabrication.
- **No usable history at all (zero days passed in)** — return the
  forecast verbatim.  This is the documented "无历史数据则不修正" rule.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def compute_stat_mean3_correction(
    forecast_today: np.ndarray,
    history_pairs: List[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Return the stat_mean3-corrected forecast for prediction day *D*.

    Parameters
    ----------
    forecast_today : np.ndarray, shape (n,)
        Day-ahead forecast for prediction day *D*.  ``n`` is the cadence
        (24, 48 or 96 — algorithm is point-count agnostic, the array
        length is authoritative).
    history_pairs : list of (forecast_arr, actual_arr)
        Up to three (forecast, actual) pairs from days ``D-1``, ``D-2``,
        ``D-3`` (order does not matter — slot-wise averaging is
        commutative).  Each array must be the same shape as
        *forecast_today*.  Pairs where either side is entirely missing
        should be omitted by the caller; per-slot NaNs are handled here.

    Returns
    -------
    np.ndarray, shape (n,)
        Corrected forecast.  Slots where no history yields a valid
        error fall back to *forecast_today* verbatim.

    Notes
    -----
    Per the design doc, the *number of days* used at slot *t* is the
    count of pairs where both forecast and actual are finite at that
    slot.  This matches "有3天用3天；有2天用2天；有1天用1天".  When all
    history is unusable, ``correction == 0`` and the forecast is
    returned unchanged.
    """
    forecast_today = np.asarray(forecast_today, dtype=np.float64)
    n = forecast_today.shape[0]

    if not history_pairs:
        return forecast_today.copy()

    # Stack errors as (n_days, n_slots).  Days with shape mismatch raise.
    errors = []
    for fcst_prev, actual_prev in history_pairs:
        fcst_prev = np.asarray(fcst_prev, dtype=np.float64)
        actual_prev = np.asarray(actual_prev, dtype=np.float64)
        if fcst_prev.shape != (n,) or actual_prev.shape != (n,):
            raise ValueError(
                f"history shape mismatch: expected ({n},), "
                f"got forecast={fcst_prev.shape}, actual={actual_prev.shape}"
            )
        err = actual_prev - fcst_prev  # NaN propagates per-slot
        errors.append(err)

    errors_arr = np.vstack(errors)            # (n_days, n_slots)
    valid_mask = np.isfinite(errors_arr)      # NaN → False
    valid_count = valid_mask.sum(axis=0)      # (n_slots,)

    # Per-slot mean error, ignoring NaN.  Where no valid history exists
    # at a slot, np.nanmean would emit a warning and return NaN — we
    # short-circuit those slots to a 0 correction instead.
    safe_errors = np.where(valid_mask, errors_arr, 0.0)
    mean_error = np.where(
        valid_count > 0,
        safe_errors.sum(axis=0) / np.maximum(valid_count, 1),
        0.0,
    )

    return forecast_today + mean_error
