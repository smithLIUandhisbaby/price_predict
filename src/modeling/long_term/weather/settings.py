"""Self-contained config reader for the weather subsystem.

Reads [weather_source], [weather_boundary_strategy], [weather_boundary_vars]
and [storage] from the active province ini (path resolved via the shared
``active_province_ini_path`` helper; optionxform=str preserves case so
index_code values like <PROV>_PU_xxx_a are safe).  Deliberately does NOT
depend on the shared Config singleton - the weather layer is a
province-modular subsystem whose config travels with it, so deploying it does
not require touching the shared config.py.
"""
from __future__ import annotations

import configparser
import os
from pathlib import Path
from typing import Dict, List, Tuple

from src.common.config import active_province_ini_path

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)


def _parser() -> configparser.ConfigParser:
    p = configparser.ConfigParser()
    p.optionxform = str  # preserve case for index_code values
    p.read(active_province_ini_path(), encoding="utf-8")
    return p


def weather_source() -> Dict[str, str]:
    p = _parser()
    return dict(p.items("weather_source")) if p.has_section("weather_source") else {}


def weather_strategy_map() -> Dict[str, str]:
    """group_code -> target index_code for weather-driven prediction."""
    p = _parser()
    return (
        dict(p.items("weather_boundary_strategy"))
        if p.has_section("weather_boundary_strategy")
        else {}
    )


def weather_vars(group_code: str) -> List[str]:
    """Return the variable names for a group (back-compat: city_mode stripped)."""
    return [v for v, _ in weather_var_specs(group_code)]


def weather_var_specs(group_code: str) -> List[Tuple[str, str]]:
    """Return [(variable, city_mode)] for a group.

    Each token in ``[weather_boundary_vars]`` may be ``var`` (city_mode=
    'mean') or ``var:per_city`` (keep one column per city).  Unknown modes
    fall back to 'mean'.
    """
    p = _parser()
    fallback = "irradiance,temperature"
    if p.has_section("weather_boundary_vars"):
        raw = p.get("weather_boundary_vars", group_code, fallback=fallback)
    else:
        raw = fallback
    specs: List[Tuple[str, str]] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            var, mode = tok.split(":", 1)
            mode = mode.strip().lower()
            specs.append((var.strip(), mode if mode in ("mean", "per_city") else "mean"))
        else:
            specs.append((tok, "mean"))
    return specs


def model_root() -> Path:
    """Return the model storage root (resolved against the project root).

    Reads ``[storage] model_root`` from the active province ini; defaults to
    the repo ``model/`` directory.  Self-contained - does not use
    ``Config.get_storage_root`` so the weather subsystem deploys without
    touching the shared config.py.
    """
    p = _parser()
    if p.has_section("storage"):
        raw = p.get("storage", "model_root", fallback="model")
    else:
        raw = "model"
    raw = raw.strip()
    return Path(raw) if os.path.isabs(raw) else (Path(_PROJECT_ROOT) / raw)


def parse_dtype_map(raw: str) -> Dict[str, str]:
    """'辐照度:irradiance,温度:temperature' -> {label: role}."""
    out: Dict[str, str] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if ":" in part:
            label, role = part.split(":", 1)
            out[label.strip()] = role.strip()
    return out
