# -*- coding: utf-8 -*-
"""
Evaluation metrics for electricity price prediction.

All functions operate on numpy arrays.  numpy is imported inside each
function body so that the module can be imported even when numpy is not
yet installed (the caller gets a clear ImportError only when a function
is actually called).
"""

from __future__ import annotations


def smape(y_pred, y_true):
    """
    Symmetric MAPE.

        smape = 2 * mean(|y_pred - y_true| / (|y_pred| + |y_true|)) * 100

    Parameters
    ----------
    y_pred : array-like
    y_true : array-like

    Returns
    -------
    float
        SMAPE value.  Returns 0.0 when the arrays are empty.
    """
    import numpy as np

    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    abs_diff = np.abs(y_pred - y_true)
    denominator = np.abs(y_pred) + np.abs(y_true)

    # Avoid division by zero: when both prediction and true are 0,
    # the error is 0 by definition.
    mask = denominator > 0.0
    ratios = np.zeros_like(abs_diff)
    ratios[mask] = abs_diff[mask] / denominator[mask]

    return float(np.mean(ratios) * 200.0)


def wmape(y_pred, y_true):
    """
    Weighted MAPE.

        wmape = sum(|y_pred - y_true|) / sum(|y_true|)

    The result is capped at 1.0 (i.e. 100 % relative error).

    Parameters
    ----------
    y_pred : array-like
    y_true : array-like

    Returns
    -------
    float
        WMAPE value (0–1).  Returns 0.0 when the arrays are empty or
        sum(|y_true|) is zero.
    """
    import numpy as np

    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    abs_diff_sum = np.sum(np.abs(y_pred - y_true))
    true_abs_sum = np.sum(np.abs(y_true))

    if true_abs_sum == 0.0:
        return 0.0

    return float(min(abs_diff_sum / true_abs_sum, 1.0))


def selfdefine_smape(y_pred, y_true):
    """
    Custom SMAPE variant.

    Per-point error is capped at 1.0:

        per_point = |y_pred - y_true| / (|y_pred| + |y_true|)
        per_point = min(per_point, 1.0)

    For points where the denominator is zero (both prediction and true
    are 0), the per-point error is replaced with the *mean* of the
    valid per-point errors.  If there are no valid points, returns 0.0.

    Final value: mean(per_point) * 200.

    Parameters
    ----------
    y_pred : array-like
    y_true : array-like

    Returns
    -------
    float
    """
    import numpy as np

    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    abs_diff = np.abs(y_pred - y_true)
    denominator = np.abs(y_pred) + np.abs(y_true)

    valid_mask = denominator > 0.0
    n_valid = np.count_nonzero(valid_mask)

    per_point = np.empty_like(abs_diff)

    if n_valid > 0:
        per_point[valid_mask] = np.minimum(
            abs_diff[valid_mask] / denominator[valid_mask], 1.0
        )
        fill_value = np.mean(per_point[valid_mask])
    else:
        fill_value = 0.0

    if n_valid < per_point.size:
        per_point[~valid_mask] = fill_value

    return float(np.mean(per_point) * 200.0)


def compute_mape(y_pred, y_true):
    """
    Standard MAPE (Mean Absolute Percentage Error).

        mape = mean(|(y_pred - y_true) / y_true|) * 100

    Points where y_true == 0 are excluded from the mean.  If no valid
    points remain, returns 0.0.

    Parameters
    ----------
    y_pred : array-like
    y_true : array-like

    Returns
    -------
    float
    """
    import numpy as np

    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    mask = y_true != 0.0
    if not np.any(mask):
        return 0.0

    ape = np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])
    return float(np.mean(ape) * 100.0)


def rmse(y_pred, y_true):
    """
    Root Mean Square Error.

    Parameters
    ----------
    y_pred : array-like
    y_true : array-like

    Returns
    -------
    float
    """
    import numpy as np

    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_pred, y_true):
    """
    Mean Absolute Error.

    Parameters
    ----------
    y_pred : array-like
    y_true : array-like

    Returns
    -------
    float
    """
    import numpy as np

    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    if y_pred.size == 0:
        return 0.0

    return float(np.mean(np.abs(y_pred - y_true)))


def compute_all_metrics(y_pred, y_true):
    """
    Compute all available metrics in a single pass.

    Parameters
    ----------
    y_pred : array-like
    y_true : array-like

    Returns
    -------
    dict
        Keys: smape, wmape, selfdefine_smape, mape, rmse, mae.
    """
    return {
        "smape": smape(y_pred, y_true),
        "wmape": wmape(y_pred, y_true),
        "selfdefine_smape": selfdefine_smape(y_pred, y_true),
        "mape": compute_mape(y_pred, y_true),
        "rmse": rmse(y_pred, y_true),
        "mae": mae(y_pred, y_true),
    }


def segment_error(y_pred, y_true, segments=4):
    """
    Compute error metrics per time segment.

    Assumes 96-point daily data.  The data is split into *segments*
    equal parts.  For each part, smape and rmse are computed.

    Parameters
    ----------
    y_pred : array-like
        Shape (n_samples,) or (n_samples, 1).
    y_true : array-like
        Same shape as y_pred.
    segments : int, default 4
        Number of equal-length segments to split the data into.

    Returns
    -------
    dict
        {segment_0: {"smape": ..., "rmse": ...}, ...}
    """
    import numpy as np

    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    y_true = np.asarray(y_true, dtype=np.float64).ravel()

    n = y_pred.shape[0]
    if n == 0 or segments <= 0:
        return {}

    segment_size = n // segments
    if segment_size == 0:
        # Fewer points than segments — each point is its own segment.
        result = {}
        for i in range(n):
            result[f"segment_{i}"] = {
                "smape": smape(y_pred[i : i + 1], y_true[i : i + 1]),
                "rmse": rmse(y_pred[i : i + 1], y_true[i : i + 1]),
            }
        return result

    result = {}
    for i in range(segments):
        start = i * segment_size
        end = start + segment_size if i < segments - 1 else n
        seg_pred = y_pred[start:end]
        seg_true = y_true[start:end]
        result[f"segment_{i}"] = {
            "smape": smape(seg_pred, seg_true),
            "rmse": rmse(seg_pred, seg_true),
        }

    return result
