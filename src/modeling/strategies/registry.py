"""Strategy registries for boundary methods / weather providers / corrections.

Registry is a plain dict — no heavy dependency.  A new province (or plugin
package) imports the ``register_*`` helpers and adds its own implementations;
the pipeline resolves them by configured name.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from src.common.errors import ConfigError

DEFAULT_CORRECTION_STRATEGY = "external_model"

BOUNDARY_METHODS: Dict[str, Callable[..., Any]] = {}
WEATHER_PROVIDERS: Dict[str, Callable[..., Any]] = {}
CORRECTION_STRATEGIES: Dict[str, Callable[[Dict[str, Any]], Any]] = {}


def register_boundary_method(name: str, fn: Callable[..., Any]) -> None:
    """Register a boundary primary-method implementation by its method name."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("boundary method name cannot be empty")
    BOUNDARY_METHODS[key] = fn


def get_boundary_method(name: str) -> Callable[..., Any]:
    """Return a registered boundary method or raise ConfigError."""
    key = (name or "").strip().lower()
    fn = BOUNDARY_METHODS.get(key)
    if fn is None:
        raise ConfigError(f"边界方法 {name!r} 未注册")
    return fn


def list_boundary_methods() -> List[str]:
    """Return sorted registered boundary method names (for docs/validation)."""
    return sorted(BOUNDARY_METHODS)


def register_weather_provider(name: str, factory: Callable[..., Any]) -> None:
    """Register a weather provider factory ``factory(conn=None) -> provider``."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("weather provider name cannot be empty")
    WEATHER_PROVIDERS[key] = factory


def create_weather_provider(name: str, conn=None) -> Any:
    """Instantiate a weather provider by its registered name."""
    key = (name or "").strip().lower()
    factory = WEATHER_PROVIDERS.get(key)
    if factory is None:
        raise ConfigError(f"天气数据提供者 {name!r} 未注册")
    return factory(conn)


def register_correction_strategy(
    name: str, factory: Callable[[Dict[str, Any]], Any]
) -> None:
    """Register a correction strategy factory ``factory(settings) -> strategy``."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("correction strategy name cannot be empty")
    CORRECTION_STRATEGIES[key] = factory


def get_correction_strategy(name: str) -> Any:
    """Resolve a correction strategy factory result or raise ConfigError."""
    key = (name or "").strip().lower()
    factory = CORRECTION_STRATEGIES.get(key)
    if factory is None:
        raise ConfigError(f"修正策略 {name!r} 未注册")
    return factory({})


def has_correction_strategy(name: str) -> bool:
    """Return whether a correction strategy is registered."""
    return (name or "").strip().lower() in CORRECTION_STRATEGIES


def list_correction_strategies() -> List[str]:
    """Return sorted registered correction strategy names."""
    return sorted(CORRECTION_STRATEGIES)
