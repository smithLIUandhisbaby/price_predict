"""
Data column name generation rules for electricity price data.

The database stores daily data as wide-format rows over the canonical
**96 columns** ``data0015`` .. ``data2400``.  This is the physical
schema of the original-data table, the clean table, and both detail
tables (``training_detail``, ``predict_detail``).  There is no
``data0000`` column — the day starts at 00:15 and the end-of-day
settlement is stored at ``data2400``.

Three cadence conventions are supported, distinguished by the
``data_point`` column on each row:

* **24-point** (hourly):       ``data0100`` .. ``data2400`` — 24 cols
* **48-point** (30-minute):    ``data0030`` .. ``data2400`` — 48 cols
* **96-point** (15-minute):    ``data0015`` .. ``data2400`` — 96 cols

For lower cadences the unused columns in the 96-wide row are simply
``NULL``.  Predictions for 24/48-point models write only to the mapped
subset of the detail table; the remaining columns stay ``NULL``.

Dynamic resolution
------------------
:func:`resolve_data_point` is the only entry point trainer / predictor
/ correlation should call to determine cadence.  It walks three
layers in order:

1. Explicit ``base_params['point']`` from
   ``biz_price_model_training_arithmetic_base``.
2. Row-level ``data_point`` column from
   ``biz_arithmetic_relevance_original_data``.
3. Default (96 unless overridden).
"""

from typing import Dict, List, Optional, Tuple

from src.common.logging import get_logger

logger = get_logger("data_rules")


def get_all_columns() -> List[str]:
    """Return the full list of 96 data column names.

    Columns run from ``data0015`` (00:15) through ``data2345``
    (15-minute intervals), followed by ``data2400`` (24:00 end-of-day
    settlement).  This is identical to the layout of
    ``biz_price_model_training_detail`` and ``biz_price_model_predict_detail``.

    There is no ``data0000``: the database standard discards the
    midnight boundary and stores it as the previous day's ``data2400``.
    """
    columns: List[str] = []
    for hour in range(24):
        for minute in (0, 15, 30, 45):
            if hour == 0 and minute == 0:
                continue              # skip data0000 — not in the schema
            columns.append(f"data{hour:02d}{minute:02d}")
    columns.append("data2400")        # 24:00 end-of-day settlement
    return columns


# ---------------------------------------------------------------------------
# Data-point-aware column helpers
# ---------------------------------------------------------------------------

_VALID_DATA_POINTS = {24, 48, 96}
"""Supported data-point values.

* ``24`` — hourly      (``data0100`` .. ``data2400``)
* ``48`` — half-hourly (``data0030`` .. ``data2400``)
* ``96`` — 15-minute   (``data0015`` .. ``data2400``)
"""

# data_point -> (start_index, step) inside the 96-element get_all_columns() list
# Indices are into the 96-wide canonical layout (data0015..data2400).
_DATA_POINT_SLICE: Dict[int, Tuple[int, int]] = {
    # 24-point: starts at data0100 (index 3 in the 96-list), every 4th column
    24: (3, 4),
    # 48-point: starts at data0030 (index 1 in the 96-list), every 2nd column
    48: (1, 2),
    # 96-point: identity — every column from index 0
    96: (0, 1),
}


def validate_data_point(data_point: int) -> None:
    """Raise ``ValueError`` if *data_point* is not one of ``{24, 48, 96}``."""
    if data_point not in _VALID_DATA_POINTS:
        raise ValueError(
            f"Unsupported data_point={data_point}. "
            f"Supported values: {sorted(_VALID_DATA_POINTS)}"
        )


def get_relevant_data_columns(data_point: int) -> List[str]:
    """Return the non-null data columns for a given *data_point*.

    Args:
        data_point: ``24``, ``48`` or ``96``.

    Returns:
        List of column-name strings — the subset of
        :func:`get_all_columns` that actually holds values at this
        cadence.

    Examples:
        >>> get_relevant_data_columns(24)[:3]
        ['data0100', 'data0200', 'data0300']
        >>> get_relevant_data_columns(48)[:3]
        ['data0030', 'data0100', 'data0130']
        >>> get_relevant_data_columns(96)[:3]
        ['data0015', 'data0030', 'data0045']
    """
    validate_data_point(data_point)
    start, step = _DATA_POINT_SLICE[data_point]
    return get_all_columns()[start::step]


def get_detail_column_mapping(data_point: int) -> List[int]:
    """Return the index mapping from flat predictions to detail-table columns.

    Since ``detail_cols`` and :func:`get_all_columns` now share the
    same 96-column layout, the mapping is just the slice offset::

        mapping[i] = start + i * step

    And the round-trip ``detail_cols[mapping[i]] == get_relevant_data_columns(dp)[i]``
    holds by construction.

    Examples:
        >>> get_detail_column_mapping(24)[:3]
        [3, 7, 11]
        >>> get_detail_column_mapping(48)[:3]
        [1, 3, 5]
        >>> get_detail_column_mapping(96)[:3]
        [0, 1, 2]
    """
    validate_data_point(data_point)
    start, step = _DATA_POINT_SLICE[data_point]
    return [start + i * step for i in range(data_point)]


def get_training_detail_columns() -> List[str]:
    """Return 96 column names for ``biz_price_model_training_detail``.

    Identical to :func:`get_all_columns` — kept as a named alias so
    write paths can document their target table.
    """
    return get_all_columns()


def get_predict_detail_columns() -> List[str]:
    """Return 96 column names for ``biz_price_model_predict_detail``.

    Identical to :func:`get_all_columns` — kept as a named alias so
    write paths can document their target table.
    """
    return get_all_columns()


# ---------------------------------------------------------------------------
# Runtime resolution
# ---------------------------------------------------------------------------

def resolve_data_point(
    base_params: Optional[Dict[str, str]] = None,
    row_data_point: Optional[object] = None,
    default: int = 96,
) -> int:
    """Resolve the effective *data_point* for a model run.

    Three-layer fallback:

    1. **Explicit** — ``base_params['point']`` (set via
       ``biz_price_model_training_arithmetic_base``).
    2. **Row metadata** — *row_data_point*, typically the
       ``data_point`` column from a single
       ``biz_arithmetic_relevance_original_data`` row.
    3. **Default** — *default* (96 unless overridden).

    Each layer is validated against :data:`_VALID_DATA_POINTS`;
    invalid values are logged and skipped.  The first valid value wins.

    Args:
        base_params: Mapping of param name → value from
            ``biz_price_model_training_arithmetic_base``.  ``None``
            and missing-key are both treated as "unspecified".
        row_data_point: Raw value of the ``data_point`` column on a
            sample data row, as varchar / int / None.
        default: Fallback when all earlier layers fail.

    Returns:
        One of ``{24, 48, 96}``.
    """
    # ---- L1: explicit base_params ----
    if base_params and "point" in base_params:
        raw = base_params["point"]
        try:
            dp = int(raw)
            validate_data_point(dp)
            logger.debug("resolve_data_point: L1 base_params.point=%d", dp)
            return dp
        except (ValueError, TypeError):
            logger.warning(
                "resolve_data_point: base_params.point=%r invalid, falling through",
                raw,
            )

    # ---- L2: row.data_point ----
    if row_data_point is not None:
        try:
            dp = int(row_data_point)
            validate_data_point(dp)
            logger.debug("resolve_data_point: L2 row.data_point=%d", dp)
            return dp
        except (ValueError, TypeError):
            logger.warning(
                "resolve_data_point: row.data_point=%r invalid, falling through",
                row_data_point,
            )

    # ---- L3: default ----
    try:
        validate_data_point(default)
    except ValueError:
        logger.error(
            "resolve_data_point: default=%r invalid, coercing to 96", default,
        )
        default = 96
    logger.info("resolve_data_point: L3 default data_point=%d", default)
    return default


# ---------------------------------------------------------------------------
# Legacy helper (kept for back-compat — prefer get_relevant_data_columns)
# ---------------------------------------------------------------------------

def get_data_columns(data_point: int) -> Tuple[List[str], str]:
    """Return column names for *data_point*, plus a comma-joined SQL fragment.

    Convenience wrapper around :func:`get_relevant_data_columns`.

    Returns:
        A 2-tuple ``(columns_list, columns_str)`` where *columns_list*
        is the ordered list of selected column names and *columns_str*
        is a comma-separated string suitable for SQL ``SELECT`` clauses.
    """
    cols = get_relevant_data_columns(data_point)
    return cols, ",".join(cols)
