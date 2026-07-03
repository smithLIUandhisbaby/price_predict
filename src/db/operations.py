import pandas as pd
from psycopg2.extras import execute_values as psy_execute_values
import logging

_logger = logging.getLogger(__name__)


def _normalise_db_nulls(df):
    """Convert pandas/NumPy missing values to Python None for DB writes.

    psycopg2 maps ``None`` to SQL NULL.  Leaving ``np.nan`` in object or
    numeric columns can persist database NaN values, which downstream tools
    may render as NAH/NaN instead of a proper NULL.
    """
    return df.astype(object).where(pd.notna(df), None)


def read_sql(conn, sql):
    """Execute SQL query and return pandas DataFrame. Raises ValueError if empty."""
    df = pd.read_sql_query(sql, conn)
    if df.empty:
        raise ValueError("Query returned empty result")
    return df


def execute_values(conn, df, table):
    """Batch insert DataFrame into table using psycopg2.extras.execute_values.

    Migrated from V3.0 PostgreSQL_fun.execute_values().

    On error: rollback and log the error.
    """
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

    Used for training results and prediction results.
    All operations in a single transaction.
    """
    cursor = conn.cursor()
    try:
        # Delete matching rows
        delete_sql = "DELETE FROM %s WHERE %s" % (table, where_clause)
        cursor.execute(delete_sql)
        deleted = cursor.rowcount
        _logger.debug("delete_and_insert: deleted %d rows from '%s'", deleted, table)

        # Insert new data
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


def query_to_dataframe(conn, sql):
    """Execute SQL and return DataFrame. Empty result returns empty DataFrame (no error)."""
    return pd.read_sql_query(sql, conn)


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
