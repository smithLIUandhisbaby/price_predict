"""General utility functions for the electricity price prediction system."""

import json
import os
import sys
import argparse
from datetime import datetime, timedelta
from typing import Any, Dict, List


def parse_time_slots(raw: Any) -> List[Dict[str, str]]:
    """解析 time_slots JSON。

    格式: [{"startDate":"2026-06-01","endDate":"2026-06-15"}, ...]
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def init_script(
    description: str,
    logger_name: str,
    extra_args: list = None,
) -> argparse.Namespace:
    """初始化脚本: argparse + logging。

    Args:
        description: Script description for argparse.
        logger_name: Logger / log-file stem (e.g. ``"train"``, ``"predict"``).
            Logs are written to ``log/base/{logger_name}_{date}.log``.
            Nothing is printed to stdout/stderr by the logging system —
            scripts emit only the final JSON result line on stdout.
        extra_args: Optional list of ``(arg_name, arg_kwargs)`` tuples
            for additional argparse arguments.  Example::

                [("--algorithm", {"type": int, "required": True, "help": "算法类型"})]
    """
    from src.common.logging import setup_logging
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-id", type=int, required=True, help="模型 ID")
    parser.add_argument("--dry-run", action="store_true", help="仅计算，不写库")
    if extra_args:
        for arg_name, arg_kwargs in extra_args:
            parser.add_argument(arg_name, **arg_kwargs)
    setup_logging(
        log_dir=os.path.join(os.path.dirname(__file__), "..", "..", "log"),
        suffix="base",
        script_name=logger_name,
    )
    return parser.parse_args()


def make_spl_string_list(string_list):
    """Convert a list/tuple of strings to SQL IN clause format.

    Input: ["a","b","c"] -> Output: "('a','b','c')"
    Empty list -> "()"
    Single item -> "('item')"
    """
    if not string_list:
        return "()"
    quoted = ", ".join(f"'{s}'" for s in string_list)
    return f"({quoted})"


def get_dates_by_range(start_date, end_date):
    """Generate list of date strings between start_date and end_date (inclusive).

    Input: '2026-01-01', '2026-01-03' -> ['2026-01-01', '2026-01-02', '2026-01-03']
    """
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    dates = []
    current = start
    while current <= end:
        dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)
    return dates


def shift_date(date_str, days):
    """Shift a date string by N days. Returns date string.

    Input: '2026-01-15', -7 -> '2026-01-08'
    """
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    shifted = dt + timedelta(days=days)
    return shifted.strftime("%Y-%m-%d")


def ensure_dir(path):
    """Create directory if it doesn't exist. Returns the path."""
    os.makedirs(path, exist_ok=True)
    return path


def format_model_path(model_dir, suffix, model_id):
    """Build model storage path: model/{suffix}/{model_id}/"""
    return os.path.join(model_dir, suffix, str(model_id), "")


def format_log_path(log_dir, suffix):
    """Build log path: log/{suffix}/"""
    return os.path.join(log_dir, suffix, "")
