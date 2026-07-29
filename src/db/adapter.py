# -*- coding: utf-8 -*-
"""Database adapter — activate CSV backend via environment variable.

Usage::

    set DB_BACKEND=csv
    python scripts/train.py --model-id 1 --algorithm 1

Or use wrapper scripts::

    python scripts/csv/train.py --model-id 1 --algorithm 1
"""

import os


def activate() -> None:
    """Set DB_BACKEND=csv to route all operations to CSV files."""
    os.environ["DB_BACKEND"] = "csv"
