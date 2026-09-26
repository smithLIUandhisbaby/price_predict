# -*- coding: utf-8 -*-
"""Architecture guard tests (Phase 4 finishing).

These checks encode the decoupling contract: the province name / business
feature literals must not leak into ``src/``, and the DB schema must be
config-driven instead of hardcoded.
"""
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

FORBIDDEN_SRC_TOKENS = [
    "psts_zj",
    "psts_platform_",
    "ZJ_PU_",
    "NMGX_PU",
    "YN_PU",
    "djycjjkj",
    "puxtfhyc",
    "pugfzclyc",
    "pufdzclyc",
    "pugdcl",
    "12000.0",
]

# Production entry points must stay province-agnostic too (config-driven).
FORBIDDEN_SCRIPTS_TOKENS = [
    "psts_zj",
    "psts_platform_",
    "ZJ_PU_",
    "NMGX_PU",
    "YN_PU",
]


def test_schema_is_config_driven():
    schema_src = (PROJECT_ROOT / "src/db/schema.py").read_text(encoding="utf-8")
    assert "get_config().get_db_schema()" in schema_src
    assert '"psts_' not in schema_src


def test_legacy_schema_suffix_api_removed():
    cfg_src = (PROJECT_ROOT / "src/common/config.py").read_text(encoding="utf-8")
    assert "VALID_SUFFIXES" not in cfg_src
    assert "get_tables_schema" not in cfg_src
    assert "touch_schema" not in cfg_src


def test_no_province_feature_literals_in_src():
    bad = []
    for p in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        text = p.read_text(encoding="utf-8")
        for tok in FORBIDDEN_SRC_TOKENS:
            if tok in text:
                bad.append((str(p.relative_to(PROJECT_ROOT)), tok))
    assert bad == [], bad


def test_no_province_literals_in_scripts():
    """scripts/ 入口脚本同样禁止省份字面量（含实验 tools 与实验目录）。"""
    bad = []
    for folder in ("scripts", "tools", "experiment"):
        for p in sorted((PROJECT_ROOT / folder).rglob("*.py")):
            text = p.read_text(encoding="utf-8")
            for tok in FORBIDDEN_SCRIPTS_TOKENS:
                if tok in text:
                    bad.append((str(p.relative_to(PROJECT_ROOT)), tok))
    assert bad == [], bad


def test_strategy_registry_has_defaults():
    from src.modeling.strategies import (
        list_boundary_methods,
        list_correction_strategies,
    )
    assert {"mean3", "mean7", "median7", "weighted_mean3", "same_weekday", "latest"} <= set(
        list_boundary_methods()
    )
    assert {"stat_mean3", "external_model"} <= set(list_correction_strategies())
