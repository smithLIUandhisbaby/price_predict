# -*- coding: utf-8 -*-
"""CSV-based database backend for local development.

Provides the same interface as src.db.operations but reads/writes
CSV files instead of PostgreSQL.  Activated by setting the
environment variable ``DB_BACKEND=csv``.

All ``conn`` parameters are ignored (accepted for API compatibility).
"""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Table name → CSV file mapping
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")

TABLE_CSV_MAP: Dict[str, str] = {
    "biz_price_model": "model.csv",
    "biz_price_model_src_index": "src_index.csv",
    "biz_price_model_original_data": "original_data.csv",
    "biz_price_model_training_arithmetic_base": "arithmetic_base.csv",
    "biz_price_model_analysis_coef": "analysis_coef.csv",
    "biz_price_model_training": "training.csv",
    "biz_price_model_training_detail": "training_detail.csv",
    "biz_price_model_training_loss_curve": "loss_curve.csv",
    "biz_price_model_training_log": "training_log.csv",
    "biz_price_model_predict_detail": "predict_detail.csv",
    "biz_price_model_predict_daily_detail": "daily_detail.csv",
    "biz_price_model_predict_long_detail": "long_detail.csv",
    "biz_price_model_predict_daily_long_detail": "daily_long_detail.csv",
}


def _resolve_csv(table_name: str) -> str:
    """Resolve a schema-qualified table name to a CSV file path."""
    short = table_name.rsplit(".", 1)[-1]
    fname = TABLE_CSV_MAP.get(short)
    if not fname:
        raise FileNotFoundError(f"No CSV mapping for table: {table_name}")
    path = os.path.join(DATA_DIR, fname)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"CSV file not found: {path}")
    return path


def _load_csv(table_name: str) -> pd.DataFrame:
    """Load a table from CSV."""
    path = _resolve_csv(table_name)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    # Convert empty strings to NaN and coerce numeric columns so the
    # business logic gets proper dtypes (matching pg_backend behaviour).
    df = df.replace("", pd.NA)
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="ignore")
        if converted.dtype != "object":
            df[col] = converted
    _logger.debug("Loaded %s: %d rows", path, len(df))
    return df


def _save_csv(table_name: str, df: pd.DataFrame) -> None:
    """Save a DataFrame back to CSV."""
    path = _resolve_csv(table_name)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    _logger.debug("Saved %s: %d rows", path, len(df))


def _extract_table_name(sql: str) -> Optional[str]:
    """Extract the table name from a FROM clause in a SQL statement."""
    m = re.search(r"FROM\s+([\w.]+)", sql, re.IGNORECASE)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# WHERE clause parser (simplified)
# ---------------------------------------------------------------------------

def _parse_where(where_clause: str) -> List[Tuple[str, str, str]]:
    """Parse a simplified WHERE clause into (column, op, value) triples.

    Supports: col = val, col != val, col > val, col < val,
              col >= val, col <= val, col IS NULL, col IS NOT NULL,
              col IN (v1, v2, ...), col LIKE pattern.
    AND / OR are supported at the top level.
    """
    if not where_clause or where_clause.strip() == "1=1":
        return []

    conditions = []
    # Split by AND (OR is not commonly used in this project)
    parts = re.split(r"\s+AND\s+", where_clause, flags=re.IGNORECASE)
    for part in parts:
        part = part.strip()
        if not part:
            continue

        # IS NULL / IS NOT NULL
        m = re.match(r"(\w+)\s+IS\s+NOT\s+NULL", part, re.IGNORECASE)
        if m:
            conditions.append((m.group(1), "IS NOT NULL", ""))
            continue
        m = re.match(r"(\w+)\s+IS\s+NULL", part, re.IGNORECASE)
        if m:
            conditions.append((m.group(1), "IS NULL", ""))
            continue

        # IN (v1, v2, ...)
        m = re.match(r"(\w+)\s+IN\s*\((.+)\)", part, re.IGNORECASE)
        if m:
            col = m.group(1)
            raw = m.group(2)
            vals = [v.strip().strip("'\"") for v in raw.split(",")]
            conditions.append((col, "IN", vals))
            continue

        # Comparison operators: >=, <=, !=, <>, >, <, =
        m = re.match(r"(\w+)\s*(>=|<=|!=|<>|>|<|=)\s*'?'?([^']*)'?;?", part, re.IGNORECASE)
        if m:
            col = m.group(1)
            op = m.group(2)
            val = m.group(3).strip().strip("'\"")
            conditions.append((col, op, val))
            continue

        # LIKE
        m = re.match(r"(\w+)\s+LIKE\s+'([^']+)'", part, re.IGNORECASE)
        if m:
            conditions.append((m.group(1), "LIKE", m.group(2)))
            continue

    return conditions


def _match_row(row: pd.Series, conditions: List[Tuple[str, str, str]]) -> bool:
    """Check if a row matches all conditions."""
    for col, op, val in conditions:
        if col not in row.index:
            return False

        cell = row[col]

        if op == "IS NULL":
            if pd.notna(cell) and str(cell) != "":
                return False
        elif op == "IS NOT NULL":
            if pd.isna(cell) or str(cell) == "":
                return False
        elif op == "IN":
            if str(cell) not in [str(v) for v in val]:
                return False
        elif op == "=":
            if str(cell) != str(val):
                return False
        elif op in ("!=", "<>"):
            if str(cell) == str(val):
                return False
        elif op == ">":
            try:
                if float(cell) <= float(val):
                    return False
            except (ValueError, TypeError):
                if str(cell) <= str(val):
                    return False
        elif op == "<":
            try:
                if float(cell) >= float(val):
                    return False
            except (ValueError, TypeError):
                if str(cell) >= str(val):
                    return False
        elif op == ">=":
            try:
                if float(cell) < float(val):
                    return False
            except (ValueError, TypeError):
                if str(cell) < str(val):
                    return False
        elif op == "<=":
            try:
                if float(cell) > float(val):
                    return False
            except (ValueError, TypeError):
                if str(cell) > str(val):
                    return False
        elif op == "LIKE":
            pattern = val.replace("%", ".*").replace("_", ".")
            if not re.fullmatch(pattern, str(cell)):
                return False
    return True


# ---------------------------------------------------------------------------
# SQL parser (simplified for project's query patterns)
# ---------------------------------------------------------------------------

def _parse_select(sql: str):
    """Parse a SELECT statement into components.

    Returns: (columns, table, where_clause, order_by, distinct_on, limit)
    """
    sql = sql.strip().rstrip(";")

    # DISTINCT ON
    distinct_on = None
    m = re.search(r"DISTINCT\s+ON\s*\(([^)]+)\)", sql, re.IGNORECASE)
    if m:
        distinct_on = [c.strip() for c in m.group(1).split(",")]

    # SELECT ... FROM
    m = re.match(r"SELECT\s+(.+?)\s+FROM\s+", sql, re.IGNORECASE)
    select_part = m.group(1) if m else "*"
    # Strip "DISTINCT ON (...)" prefix so column parsing sees only the
    # actual column list.
    select_part = re.sub(r"DISTINCT\s+ON\s*\([^)]+\)\s*", "", select_part, flags=re.IGNORECASE).strip()
    if not select_part:
        select_part = "*"

    # FROM table
    table = _extract_table_name(sql)

    # WHERE
    where_match = re.search(r"\s+WHERE\s+(.+?)(?:\s+ORDER\s+BY|\s+LIMIT|$)", sql, re.IGNORECASE)
    where_clause = where_match.group(1).strip() if where_match else ""

    # ORDER BY
    order_match = re.search(r"ORDER\s+BY\s+(.+?)(?:\s+LIMIT|$)", sql, re.IGNORECASE)
    order_by = []
    if order_match:
        raw = order_match.group(1).strip()
        for part in raw.split(","):
            part = part.strip()
            # Handle NULLS FIRST / NULLS LAST
            nulls_first = "NULLS FIRST" in part.upper()
            nulls_last = "NULLS LAST" in part.upper()
            col_name = re.sub(r"\s+NULLS\s+(FIRST|LAST)", "", part, flags=re.IGNORECASE).strip()
            # Handle DESC / ASC
            desc = "DESC" in part.upper()
            order_by.append((col_name, desc, nulls_first))

    # LIMIT
    limit = None
    limit_match = re.search(r"\s+LIMIT\s+(\d+)", sql, re.IGNORECASE)
    if limit_match:
        limit = int(limit_match.group(1))

    return select_part, table, where_clause, order_by, distinct_on, limit


# ---------------------------------------------------------------------------
# Public API (matches src.db.operations interface)
# ---------------------------------------------------------------------------

def query_to_dataframe(conn, sql: str) -> pd.DataFrame:
    """Parse SQL and query CSV data.

    Supports: SELECT, DISTINCT ON, WHERE, ORDER BY, LIMIT.
    """
    select_part, table, where_clause, order_by, distinct_on, limit = _parse_select(sql)

    if not table:
        _logger.error("Could not parse table from SQL: %s", sql)
        return pd.DataFrame()

    try:
        df = _load_csv(table)
    except FileNotFoundError as e:
        _logger.warning("CSV not found, returning empty DataFrame: %s", e)
        return pd.DataFrame()

    # Parse WHERE conditions
    conditions = _parse_where(where_clause) if where_clause else []

    # Filter rows
    if conditions:
        mask = df.apply(lambda row: _match_row(row, conditions), axis=1)
        df = df[mask].copy()

    # DISTINCT ON: group by columns, keep first row per group
    if distinct_on:
        # Sort by the distinct_on columns first, then apply source NULLS FIRST priority
        sort_cols = []
        for col in distinct_on:
            if col in df.columns:
                sort_cols.append(col)

        # Add source column for NULLS FIRST ordering if present
        if "source" in df.columns:
            # source IS NULL should come first → sort by source with na_position='first'
            df["_source_sort"] = df["source"].apply(lambda x: 0 if x == "" or pd.isna(x) else 1)
            sort_cols_with_source = sort_cols + ["_source_sort"]
        else:
            sort_cols_with_source = sort_cols

        if sort_cols_with_source:
            df = df.sort_values(sort_cols_with_source, na_position="first")
            df = df.drop_duplicates(subset=sort_cols, keep="first")
            if "_source_sort" in df.columns:
                df = df.drop(columns=["_source_sort"])

    # ORDER BY
    if order_by:
        sort_cols = []
        ascending = []
        na_position = []
        for col_name, desc, nulls_first in order_by:
            if col_name in df.columns:
                sort_cols.append(col_name)
                ascending.append(not desc)
                na_position.append("first" if nulls_first else "last")
        if sort_cols:
            # pandas <1.9 only accepts a string, not a list, for na_position
            na_pos = na_position[0] if na_position else "last"
            df = df.sort_values(sort_cols, ascending=ascending, na_position=na_pos)

    # LIMIT
    if limit is not None:
        df = df.head(limit)

    # SELECT specific columns (if not SELECT *)
    if select_part.strip() != "*":
        cols = [c.strip() for c in select_part.split(",")]
        available = [c for c in cols if c in df.columns]
        if available:
            df = df[available]

    _logger.debug("query_to_dataframe: returned %d rows for table '%s'", len(df), table)
    return df.reset_index(drop=True)


def execute_values(conn, df, table: str) -> None:
    """Batch insert DataFrame rows into CSV."""
    if df.empty:
        return

    try:
        existing = _load_csv(table)
        combined = pd.concat([existing, df], ignore_index=True)
    except FileNotFoundError:
        combined = df

    _save_csv(table, combined)
    _logger.info("execute_values: inserted %d rows into '%s'", len(df), table)


def delete_where(conn, table: str, where_clause: str) -> int:
    """Delete matching rows from CSV. Returns number of rows deleted."""
    try:
        df = _load_csv(table)
    except FileNotFoundError:
        return 0

    original_len = len(df)
    conditions = _parse_where(where_clause) if where_clause else []

    if conditions:
        mask = df.apply(lambda row: not _match_row(row, conditions), axis=1)
        df = df[mask].copy()
    else:
        df = df.iloc[0:0]

    _save_csv(table, df)
    deleted = original_len - len(df)
    _logger.debug("delete_where: deleted %d rows from '%s'", deleted, table)
    return deleted


def delete_and_insert(conn, df, table: str, where_clause: str) -> None:
    """Idempotent write: delete matching rows, then insert new data."""
    delete_where(conn, table, where_clause)
    if not df.empty:
        execute_values(conn, df, table)
    _logger.info(
        "delete_and_insert on '%s': inserted %d rows",
        table, len(df),
    )


def insert_dataframe(conn, df, table: str) -> None:
    """Insert DataFrame into CSV. Does NOT delete existing data first."""
    execute_values(conn, df, table)


def update_row(conn, table: str, set_fields: dict, where_clause: str) -> int:
    """UPDATE table SET col=val, ... WHERE where_clause. Returns rows affected."""
    try:
        df = _load_csv(table)
    except FileNotFoundError:
        return 0

    conditions = _parse_where(where_clause) if where_clause else []
    original_len = len(df)

    if conditions:
        mask = df.apply(lambda row: _match_row(row, conditions), axis=1)
        for col, val in set_fields.items():
            df.loc[mask, col] = str(val) if val is not None else ""
        updated = mask.sum()
    else:
        for col, val in set_fields.items():
            df[col] = str(val) if val is not None else ""
        updated = original_len

    _save_csv(table, df)
    _logger.debug("update_row: updated %d rows in '%s'", updated, table)
    return int(updated)


def execute_raw(conn, sql: str, params=None) -> int:
    """Execute arbitrary SQL against CSV. Supports DELETE and UPDATE."""
    sql_lower = sql.strip().lower()

    if sql_lower.startswith("delete"):
        m = re.search(r"DELETE\s+FROM\s+([\w.]+)\s+WHERE\s+(.+)", sql, re.IGNORECASE)
        if m:
            table = m.group(1)
            where_clause = m.group(2).strip()
            return delete_where(conn, table, where_clause)
        return 0

    if sql_lower.startswith("update"):
        m = re.search(
            r"UPDATE\s+([\w.]+)\s+SET\s+(.+?)\s+WHERE\s+(.+)",
            sql, re.IGNORECASE,
        )
        if m:
            table = m.group(1)
            set_part = m.group(2).strip()
            where_clause = m.group(3).strip()
            set_fields = {}
            for part in set_part.split(","):
                k, v = part.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"%s")
                if v == "NOW()":
                    from datetime import datetime
                    v = datetime.now().isoformat()
                set_fields[k] = v
            return update_row(conn, table, set_fields, where_clause)
        return 0

    _logger.warning("execute_raw: unsupported SQL pattern: %s", sql[:80])
    return 0
