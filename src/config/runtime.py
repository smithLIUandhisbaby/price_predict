"""Runtime helpers for the province configuration layer.

Thin accessors over the existing ``Config`` singleton so the rest of the code
base can resolve the active province parameters without importing province
literals.
"""
from __future__ import annotations

from src.common.config import get_config
from src.common.errors import ConfigError


def get_db_schema() -> str:
    """Return the active DB schema (from config.ini [database] schema)."""
    return get_config().get_db_schema()


def get_database() -> str:
    """Return the active DB name (from config.ini [database] database)."""
    return str(get_config().get_db_connection_params().get("database", "") or "")


def require_script_param(section: str, key: str) -> str:
    """Return a required province parameter, raising if missing/empty.

    Replaces silent province-specific fallbacks with explicit failures.
    """
    value = get_config().get_script_param(section, key)
    if value is None or not value.strip():
        raise ConfigError(
            f"缺少必需配置 [{section}] {key}（请在 config/provinces/<省>.ini 中配置）"
        )
    return value.strip()
