# -*- coding: utf-8 -*-
"""Backend-agnostic database operations.

Routes to PostgreSQL or CSV backend based on ``DB_BACKEND`` env var.
Business modules import from here — they never know which backend is active.

Usage::

    from src.db.operations import query_to_dataframe, delete_and_insert

    # Or via wrapper script:
    set DB_BACKEND=csv
    python scripts/train.py --model-id 1 --algorithm 1
"""

import os

_backend = os.environ.get("DB_BACKEND", "postgres").strip().lower()

if _backend == "csv":
    from src.db.csv_backend import (
        query_to_dataframe,
        execute_values,
        delete_where,
        delete_and_insert,
        insert_dataframe,
        update_row,
        execute_raw,
    )
else:
    from src.db.pg_backend import (
        query_to_dataframe,
        execute_values,
        delete_where,
        delete_and_insert,
        insert_dataframe,
        update_row,
        execute_raw,
    )
