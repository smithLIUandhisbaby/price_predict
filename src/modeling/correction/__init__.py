# -*- coding: utf-8 -*-
"""Boundary-condition auto-correction module.

Provides :func:`run_boundary_correction` (DB-layer orchestrator) and
:func:`compute_stat_mean3_correction` (pure-numpy algorithm).
"""

from .stat_mean3 import compute_stat_mean3_correction  # noqa: F401
