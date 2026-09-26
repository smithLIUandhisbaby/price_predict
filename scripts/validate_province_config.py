# -*- coding: utf-8 -*-
"""Validate that the active province configuration is complete.

Checks the pieces a new province must declare before any pipeline script can
run: DB schema / connection params, required mid/long boundary groups (index +
method + fallback), and the correction thresholds (when the correction branch
is enabled).

Output follows the repo stdout contract: a single JSON line
``{"status": "success|failed", "errorMsg": "..."}`` and a non-zero exit code
when validation fails.
"""
from __future__ import annotations

import json
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.common.config import get_config
from src.config.runtime import get_db_schema


def _validate() -> List[str]:
    cfg = get_config()
    errors: List[str] = []

    # ---- 1. DB schema / connection ----
    try:
        get_db_schema()
    except Exception as exc:  # noqa: BLE001
        errors.append(f"DB schema: {exc}")
    db = cfg.get_db_connection_params()
    for key, label in (("database", "database"), ("user", "user"), ("password", "password")):
        if not db.get(key):
            errors.append(f"数据库连接缺少 {label}")

    # ---- 2. mid/long boundary groups ----
    try:
        groups = cfg.get_boundary_required_groups()
    except Exception as exc:  # noqa: BLE001
        errors.append(f"boundary_required_groups: {exc}")
        groups = []

    index_map = cfg.get_mid_long_boundary_index_map()
    method_map = cfg.get_mid_long_boundary_method_map()
    fallback_map = cfg.get_mid_long_boundary_fallback_method_map()
    for g in groups:
        if not index_map.get(g):
            errors.append(f"[mid_long_boundary_index] 缺少 {g}")
        if not method_map.get(g):
            errors.append(f"[mid_long_boundary_method] 缺少 {g}")
        if not fallback_map.get(g):
            errors.append(f"[mid_long_boundary_fallback_method] 缺少 {g}")

    # ---- 3. correction thresholds (only when branch enabled) ----
    correction = cfg.get_puwld_correction_settings()
    if correction and correction.get("enabled"):
        for key in (
            "target_like", "feature_likes", "load_group",
            "day_median_min", "load_ratio_min", "stuck_unique_ratio",
            "train_lookback_days", "min_train_days",
        ):
            if not correction.get(key):
                errors.append(f"[puwld_correction] 缺少 {key}")

    return errors


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--dry-run" in argv:
        argv.remove("--dry-run")

    errors = _validate()
    if errors:
        print(json.dumps({
            "status": "failed",
            "errorMsg": "; ".join(errors),
        }, ensure_ascii=False))
        return 1
    print(json.dumps({"status": "success", "errorMsg": ""}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
