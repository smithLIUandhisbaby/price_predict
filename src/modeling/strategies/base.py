"""Strategy contracts (protocols and contexts).

These are lightweight structural contracts, not runtime base classes — any
callable/object matching the signature can be registered.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Protocol, Tuple

import pandas as pd


class WeatherProvider(Protocol):
    """Object able to load forecast weather for a list of dates.

    ``load`` returns a DataFrame with at least ``data_date`` and ``hour``
    columns, plus one column per requested variable (or variable__city).
    """

    schema: str

    def load(
        self, dates: List[str], var_specs: List[Tuple[str, str]]
    ) -> pd.DataFrame:
        ...


class BoundaryMethod(Protocol):
    """Callable ``(history_df, target_date, data_cols) -> np.ndarray | None``."""

    def __call__(self, history_df: Any, target_date: str, data_cols: List[str]) -> Any:
        ...


@dataclass(frozen=True)
class CorrectionStrategyContract:
    """Metadata attached to a registered correction strategy."""

    name: str
    description: str = ""


class CorrectionStrategy(Protocol):
    """Object able to correct a boundary forecast for one (index, date)."""

    name: str

    def correct(self, context: Any) -> Any:
        ...
