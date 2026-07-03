# -*- coding: utf-8 -*-
"""Resolve configured mid/long-term boundary indicator mappings."""

from __future__ import annotations

from typing import Dict, Iterable, List

from src.common.errors import ConfigError

REQUIRED_BOUNDARY_GROUPS: List[str] = [
    "djycjjkj",
    "puxtfhyc",
    "pugfzclyc",
    "pufdzclyc",
    "puwld",
]


def resolve_boundary_index_map(config) -> Dict[str, str]:
    """Return validated group-code → actual index_code mapping from config.

    First version is intentionally config-first and strict.  Runtime LIKE-based
    DB resolution is left as a later enhancement so production predictions are
    deterministic.
    """
    mapping = config.get_mid_long_boundary_index_map()
    missing = [code for code in REQUIRED_BOUNDARY_GROUPS if not mapping.get(code)]
    if missing:
        raise ConfigError(
            "中长期边界指标配置缺失: "
            + ", ".join(missing)
            + "；请检查 script_config.ini [mid_long_boundary_index]"
        )
    return {code: str(mapping[code]).strip() for code in REQUIRED_BOUNDARY_GROUPS}


def invert_boundary_index_map(mapping: Dict[str, str]) -> Dict[str, str]:
    """Return actual index_code → group-code mapping."""
    return {index_code: group_code for group_code, index_code in mapping.items()}


def selected_boundary_indices(
    feature_codes: Iterable[str],
    mapping: Dict[str, str],
) -> Dict[str, str]:
    """Return group-code → index_code entries that are in selected features."""
    selected = set(feature_codes)
    return {group: idx for group, idx in mapping.items() if idx in selected}
