"""Boundary-condition prediction strategy contracts."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StrategyContext:
    """Inputs shared by all boundary strategies."""

    conn: object
    index_code: str
    predict_date: str
    target_date: str
    data_point: int