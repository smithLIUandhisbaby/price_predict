# -*- coding: utf-8 -*-
"""Resolve configured mid/long-term boundary indicator mappings."""

from __future__ import annotations

from typing import Dict, List

from src.common.errors import ConfigError

def _required_groups(config) -> List[str]:
    """Return required boundary group codes from the province config."""
    groups = config.get_boundary_required_groups()
    return list(groups) if groups else []


def resolve_boundary_index_map(config) -> Dict[str, str]:
    """Return validated group-code → actual index_code mapping from config.

    First version is intentionally config-first and strict.  Runtime LIKE-based
    DB resolution is left as a later enhancement so production predictions are
    deterministic.
    """
    mapping = config.get_mid_long_boundary_index_map()
    required = _required_groups(config)
    missing = [code for code in required if not mapping.get(code)]
    if missing:
        raise ConfigError(
            "中长期边界指标配置缺失: "
            + ", ".join(missing)
            + "；请检查 config/provinces/<省>.ini [mid_long_boundary_index]"
        )
    return {code: str(mapping[code]).strip() for code in required}


def invert_boundary_index_map(mapping: Dict[str, str]) -> Dict[str, str]:
    """Return actual index_code → group-code mapping."""
    return {index_code: group_code for group_code, index_code in mapping.items()}
