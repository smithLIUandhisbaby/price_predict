# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.correction.puwld_anomaly``.

覆盖实验报告中的四种污染模式 (P1 常数平台 / P2 近零 / P3 负值 /
P4 半日塌陷)、正常日不误报、负荷缺失退化路径以及 like 解析。
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.modeling.correction import puwld_anomaly as pa

SETTINGS = {
    "day_median_min": 12000.0,
    "load_ratio_min": 0.15,
    "stuck_unique_ratio": 0.5,
}


def _normal_day(n=96, base=23000.0, seed=0):
    """正常日曲线: 2万+ 均值、连续波动 (唯一值多、无负值)。"""
    rng = np.random.RandomState(seed)
    tod = np.linspace(0, 2 * np.pi, n)
    return base + 4000.0 * np.sin(tod - np.pi / 2) + rng.uniform(0, 50, n)


def _normal_load(n=96, base=66000.0, seed=1):
    rng = np.random.RandomState(seed)
    tod = np.linspace(0, 2 * np.pi, n)
    return base + 9000.0 * np.sin(tod - np.pi / 2) + rng.uniform(0, 50, n)


class TestDetectAnomaly:

    def test_normal_day_not_flagged(self):
        is_bad, mask = pa.detect_anomaly(_normal_day(), _normal_load(), SETTINGS)
        assert not is_bad
        assert not mask.any()

    def test_p1_constant_platform(self):
        """P1: 全天卡在低值平台 (如 2200MW) — 卡值 + 低中位数。"""
        vals = np.full(96, 2200.0)
        is_bad, mask = pa.detect_anomaly(vals, _normal_load(), SETTINGS)
        assert is_bad
        assert mask.all()

    def test_p2_near_zero_collapse(self):
        vals = np.full(96, 50.0)
        vals[0] = 21000.0                      # 00:15 保留原值 (真实案例模式)
        is_bad, mask = pa.detect_anomaly(vals, _normal_load(), SETTINGS)
        assert is_bad
        assert mask[1:].all()
        assert not mask[0]                     # 首点正常，不替换

    def test_p3_negative_values(self):
        vals = _normal_day()
        vals[40:56] = -800.0
        is_bad, mask = pa.detect_anomaly(vals, _normal_load(), SETTINGS)
        assert is_bad
        assert mask[40:56].all()
        assert not mask[:40].any()             # 正常段不替换

    def test_p4_half_day_collapse(self):
        """P4: 仅白天塌陷，夜间正常 — 日级异常但只替换塌陷段。"""
        vals = _normal_day()
        day_slots = slice(24, 88)              # 06:00~22:00
        vals[day_slots] = 1500.0
        is_bad, mask = pa.detect_anomaly(vals, _normal_load(), SETTINGS)
        assert is_bad
        assert mask[day_slots].all()
        assert not mask[:24].any()
        assert not mask[88:].any()

    def test_ratio_only_anomaly_needs_load(self):
        """中位数高于绝对阈值但负荷比塌陷 — 仅当负荷可用时检出。"""
        vals = np.full(96, 13000.0) + np.arange(96)     # 唯一值充足、>12000
        load = np.full(96, 95000.0)                     # 比值 ~0.137 < 0.15
        is_bad, _ = pa.detect_anomaly(vals, load, SETTINGS)
        assert is_bad
        # 负荷缺失时退化为纯阈值判定 → 不误报
        is_bad_no_load, mask = pa.detect_anomaly(vals, None, SETTINGS)
        assert not is_bad_no_load
        assert not mask.any()

    def test_high_platform_stuck_falls_back_to_full_mask(self):
        """高位卡值: 日级异常 (唯一值塌缩) 但逐点规则不命中 → 全天兜底。"""
        vals = np.full(96, 25000.0)
        is_bad, mask = pa.detect_anomaly(vals, _normal_load(), SETTINGS)
        assert is_bad
        assert mask.all()

    def test_all_nan_returns_not_anomalous(self):
        vals = np.full(96, np.nan)
        is_bad, mask = pa.detect_anomaly(vals, None, SETTINGS)
        assert not is_bad
        assert not mask.any()

    def test_nan_points_never_masked(self):
        vals = np.full(96, 100.0)
        vals[10:20] = np.nan
        is_bad, mask = pa.detect_anomaly(vals, None, SETTINGS)
        assert is_bad
        assert not mask[10:20].any()

    def test_24_point_cadence(self):
        vals = np.full(24, 300.0)
        is_bad, mask = pa.detect_anomaly(vals, None, SETTINGS)
        assert is_bad
        assert mask.shape == (24,)
        assert mask.all()


class TestResolveIndexCodesByLike:

    def _run(self, df_by_key):
        """df_by_key: like_key -> DataFrame returned by query_to_dataframe."""
        calls = []

        def fake_query(conn, sql):
            for key, df in df_by_key.items():
                if f"'%{key}%'" in sql:
                    calls.append(key)
                    return df
            return pd.DataFrame()

        with patch.object(pa, "query_to_dataframe", side_effect=fake_query):
            resolved = pa.resolve_index_codes_by_like(
                MagicMock(), list(df_by_key.keys()),
            )
        return resolved, calls

    def test_single_match(self):
        resolved, _ = self._run({
            "puxtfhyc": pd.DataFrame({"index_code": ["ZJ_PU_puxtfhyc_a"]}),
        })
        assert resolved == {"puxtfhyc": "ZJ_PU_puxtfhyc_a"}

    def test_multi_match_takes_shortest(self):
        resolved, _ = self._run({
            "puwld": pd.DataFrame({
                "index_code": ["ZJ_PU_puwld_a_backup", "ZJ_PU_puwld_a"],
            }),
        })
        assert resolved == {"puwld": "ZJ_PU_puwld_a"}

    def test_no_match_key_absent(self):
        resolved, _ = self._run({
            "puxnyzclyc": pd.DataFrame(),
            "pugdcl": pd.DataFrame({"index_code": ["ZJ_PU_pugdcl_a"]}),
        })
        assert "puxnyzclyc" not in resolved
        assert resolved["pugdcl"] == "ZJ_PU_pugdcl_a"

    def test_sql_uses_like(self):
        captured = {}

        def fake_query(conn, sql):
            captured["sql"] = sql
            return pd.DataFrame({"index_code": ["ZJ_PU_puwld_a"]})

        with patch.object(pa, "query_to_dataframe", side_effect=fake_query):
            pa.resolve_index_codes_by_like(MagicMock(), ["puwld"])
        assert "LIKE '%puwld%'" in captured["sql"]
