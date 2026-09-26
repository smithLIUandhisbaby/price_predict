"""Modular weather data layer for weather-driven boundary prediction.

Reusable across provinces: the concrete table/schema/city mapping is
config-driven (see [weather_source] in the active province ini), so swapping to
another database only changes config, not code.
"""
from src.modeling.long_term.weather.base import WeatherProvider
from src.modeling.long_term.weather.transform import (
    align_cadence,
    build_features,
    slot_hour,
)
from src.modeling.long_term.weather.model import WeatherIndexModel

__all__ = [
    "WeatherProvider",
    "align_cadence",
    "build_features",
    "slot_hour",
    "WeatherIndexModel",
]