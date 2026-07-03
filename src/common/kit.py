"""General utility functions for the electricity price prediction system."""

import json
import os
import argparse
from datetime import datetime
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
