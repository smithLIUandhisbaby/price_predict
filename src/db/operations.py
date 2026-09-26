# -*- coding: utf-8 -*-
"""Database operations facade.

Re-exports the PostgreSQL/KingbaseES backend. Business modules import
from here and never touch the backend module directly.

Usage::

    from src.db.operations import query_to_dataframe, delete_and_insert
"""

from src.db.pg_backend import (
    query_to_dataframe,
    execute_values,
    delete_where,
    delete_and_insert,
    insert_dataframe,
    update_row,
    execute_raw,
)

__all__ = [
    "query_to_dataframe",
    "execute_values",
    "delete_where",
    "delete_and_insert",
    "insert_dataframe",
    "update_row",
    "execute_raw",
]
