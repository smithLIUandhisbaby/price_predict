"""Weather data provider protocol and shared constants."""
from __future__ import annotations

from typing import List, Protocol, runtime_checkable

import pandas as pd

# Canonical weather variable roles. The Chinese ``data_type`` labels in the
# mete table are mapped to these via [weather_source] ``data_type_map``.
WEATHER_VARS = ("irradiance", "temperature", "wind_speed", "wind_dir", "precip")


@runtime_checkable
class WeatherProvider(Protocol):
    """Loads and city-aggregates weather for the given dates/variables.

    The returned frame has one row per ``(data_date, hour)`` with ``hour`` in
    ``1..24`` and one float column per requested variable.  City aggregation
    (mean / subset / weighted) is the provider's responsibility and is driven
    by ``[weather_source]`` config - this keeps the strategy layer
    province-agnostic.
    """

    def load(self, dates: List[str], variables: List[str]) -> pd.DataFrame:
        ...