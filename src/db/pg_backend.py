# -*- coding: utf-8 -*-
"""PostgreSQL backend — all psycopg2 operations live here.

This module contains the original database implementation extracted
from ``operations.py``.  Business modules never import from here
directly — they go through ``operations.py`` which routes to the
active backend.
"""

from __future__ import annotations

import hashlib
import logging

import pandas as pd
from psycopg2.extras import execute_values as psy_execute_values

_logger = logging.getLogger(__name__)


def _normalise_db_nulls(df):
    """Convert pandas/NumPy missing values to Python None for DB writes."""
    return df.astype(object).where(pd.notna(df), None)


def query_to_dataframe(conn, sql):
    """Execute SQL and return DataFrame. Empty result returns empty DataFrame."""
    return pd.read_sql_query(sql, conn)


def execute_values(conn, df, table):
    """Batch insert DataFrame into table using psycopg2.extras.execute_values."""
    safe_df = _normalise_db_nulls(df)
    tuples = [tuple(x) for x in safe_df.to_numpy()]
    cols = ",".join(list(df.columns))
    query = "INSERT INTO %s(%s) VALUES %%s" % (table, cols)
    cursor = conn.cursor()
    try:
        psy_execute_values(cursor, query, tuples)
        conn.commit()
    except Exception as error:
        conn.rollback()
        _logger.error("execute_values failed for table '%s': %s", table, error)
        raise


def delete_where(conn, table, where_clause):
    """DELETE FROM table WHERE where_clause. Returns number of rows deleted."""
    sql = "DELETE FROM %s WHERE %s" % (table, where_clause)
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        deleted = cursor.rowcount
        conn.commit()
        _logger.debug("Deleted %d rows from '%s'", deleted, table)
        return deleted
    except Exception as error:
        conn.rollback()
        _logger.error("delete_where failed on table '%s': %s", table, error)
        raise


def delete_and_insert(conn, df, table, where_clause):
    """Idempotent write: DELETE matching rows, then INSERT new data.

    Uses a PostgreSQL transaction-level advisory lock keyed on the
    *where_clause* to serialise concurrent writes for the same
    idempotency key, preventing duplicate rows from racing DELETE +
    INSERT transactions.
    """
    cursor = conn.cursor()
    try:
        lock_key = int(hashlib.md5(where_clause.encode()).hexdigest()[:16], 16)
        lock_key = lock_key % (2 ** 63)
        cursor.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))

        delete_sql = "DELETE FROM %s WHERE %s" % (table, where_clause)
        cursor.execute(delete_sql)
        deleted = cursor.rowcount
        _logger.debug("delete_and_insert: deleted %d rows from '%s'", deleted, table)

        if not df.empty:
            safe_df = _normalise_db_nulls(df)
            tuples = [tuple(x) for x in safe_df.to_numpy()]
            cols = ",".join(list(df.columns))
            insert_sql = "INSERT INTO %s(%s) VALUES %%s" % (table, cols)
            psy_execute_values(cursor, insert_sql, tuples)

        conn.commit()
        inserted = len(df)
        _logger.info(
            "delete_and_insert on '%s': deleted %d, inserted %d", table, deleted, inserted
        )
    except Exception as error:
        conn.rollback()
        _logger.error("delete_and_insert failed on table '%s': %s", table, error)
        raise


def insert_dataframe(conn, df, table):
    """Insert DataFrame into table. Does NOT delete existing data first."""
    cursor = conn.cursor()
    try:
        safe_df = _normalise_db_nulls(df)
        tuples = [tuple(x) for x in safe_df.to_numpy()]
        cols = ",".join(list(df.columns))
        insert_sql = "INSERT INTO %s(%s) VALUES %%s" % (table, cols)
        psy_execute_values(cursor, insert_sql, tuples)
        conn.commit()
        _logger.debug("insert_dataframe: inserted %d rows into '%s'", len(df), table)
    except Exception as error:
        conn.rollback()
        _logger.error("insert_dataframe failed on table '%s': %s", table, error)
        raise


def update_row(conn, table, set_fields: dict, where_clause: str) -> int:
    """UPDATE table SET col=val, ... WHERE where_clause. Returns rows affected."""
    set_parts = ", ".join(f"{k} = %s" for k in set_fields)
    sql = "UPDATE %s SET %s WHERE %s" % (table, set_parts, where_clause)
    values = list(set_fields.values())
    cursor = conn.cursor()
    try:
        cursor.execute(sql, values)
        updated = cursor.rowcount
        conn.commit()
        _logger.debug("update_row: updated %d rows in '%s'", updated, table)
        return updated
    except Exception as error:
        conn.rollback()
        _logger.error("update_row failed on table '%s': %s", table, error)
        raise


def execute_raw(conn, sql: str, params=None) -> int:
    """Execute arbitrary SQL (DELETE, UPDATE, etc.). Returns rowcount."""
    cursor = conn.cursor()
    try:
        cursor.execute(sql, params)
        affected = cursor.rowcount
        conn.commit()
        return affected
    except Exception as error:
        conn.rollback()
        _logger.error("execute_raw failed: %s", error)
        raise
