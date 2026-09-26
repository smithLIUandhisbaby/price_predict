"""Strategy plugin layer (Phase 5).

Formal registry points so new provinces can plug in custom boundary methods,
weather providers and correction strategies without modifying the core
pipeline.  Default Zhejiang-neutral built-ins are registered here.
"""
from src.modeling.strategies.registry import (  # noqa: F401
    register_boundary_method,
    get_boundary_method,
    register_weather_provider,
    create_weather_provider,
    register_correction_strategy,
    get_correction_strategy,
    has_correction_strategy,
    list_boundary_methods,
    list_correction_strategies,
    DEFAULT_CORRECTION_STRATEGY,
)
from src.modeling.strategies import correction as _correction_strategies  # noqa: F401
from src.modeling.strategies import base as _base  # noqa: F401

# Eagerly import built-in implementations so the registry is populated as soon
# as this package is imported (the pipeline only depends on the registry).
from src.modeling.long_term import boundary_methods as _boundary_methods  # noqa: F401,E402
from src.modeling.long_term.weather import pg_provider as _pg_provider  # noqa: F401,E402

__all__ = [
    "register_boundary_method", "get_boundary_method",
    "register_weather_provider", "create_weather_provider",
    "register_correction_strategy", "get_correction_strategy",
    "has_correction_strategy", "list_boundary_methods",
    "list_correction_strategies", "DEFAULT_CORRECTION_STRATEGY",
]
