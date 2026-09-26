"""Built-in correction strategy registrations (Phase 5).

Registers the two built-in strategies:
  * ``stat_mean3``     — pure statistical 3-day mean correction.
  * ``external_model`` — anomaly-detection + LightGBM model rebuild for the
    external-power (外来电/外购电) branch.  This is the default and preserves
    the historical behaviour.

A new province can register its own strategy and set
``[puwld_correction] strategy = <name>`` to opt in.
"""
from __future__ import annotations

from typing import Any, Dict

from src.modeling.strategies.registry import (
    DEFAULT_CORRECTION_STRATEGY,
    register_correction_strategy,
)


def _stat_mean3_factory(_settings: Dict[str, Any]) -> str:
    return "stat_mean3"


def _external_model_factory(_settings: Dict[str, Any]) -> str:
    return DEFAULT_CORRECTION_STRATEGY


def _install() -> None:
    register_correction_strategy("stat_mean3", _stat_mean3_factory)
    register_correction_strategy(DEFAULT_CORRECTION_STRATEGY, _external_model_factory)


_install()
