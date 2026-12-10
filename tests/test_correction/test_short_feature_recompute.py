# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.correction.short_feature_recompute``.

契约：开关前提不满足零介入；公式重算含符号；puwld 走前三天预测替代
（D-1~D-3 预测曲线逐点均值，实际值不参与；历史日缺失/长度不一致剔除，
全部缺失退化为原曲线，NaN 点回填当日原值）；预测日子指标缺失/长度
不一致用前三天预测均值替代，替代不可用保留原曲线；历史日子指标缺失
保留原曲线；重算结果原地覆写 curves 且预测日曲线随返回值交付（供落库）。
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.modeling.correction import short_feature_recompute as sfr_mod

N = 4
D_P = "2026-06-25"
D1 = "2026-06-24"
D2 = "2026-06-23"
D3 = "2026-06-22"
# 窗口外前置 3 天：镜像调用方为前三天预测替代多取的取数窗口
H3 = "2026-06-21"
H2 = "2026-06-20"
H1 = "2026-06-19"
ALL_DAYS = (H1, H2, H3, D3, D2, D1, D_P)
WINDOW_DAYS = (D3, D2, D1, D_P)

SHORT = "ZJ_PU_djycjjkj_a"
A = "ZJ_PU_puxtfhyc_a"     # +
B = "ZJ_PU_pugfzclyc_a"    # -
P = "ZJ_PU_puwld_a"        # -
G = "ZJ_PU_pugdcl_a"       # -

FORMULA_MAP = {"djycjjkj": "puxtfhyc - pugfzclyc - puwld - pugdcl"}
INDEX_MAP = {
    "djycjjkj": SHORT,
    "puxtfhyc": A,
    "pugfzclyc": B,
    "puwld": P,
    "pugdcl": G,
}
# 反查只使用 key（fc），value 不再参与（实际披露指标已退出修正）
CORRECTION_MAP = {P: "ZJ_PU_pusjwld_a"}
PUWLD_ON = {"enabled": True, "target_like": "puwld"}
PUWLD_OFF = {"enabled": False, "target_like": "puwld"}

_ANCHOR = "2026-06-18"


def _off(day: str) -> float:
    from datetime import datetime as _dt

    d = _dt.strptime(day, "%Y-%m-%d").date()
    a = _dt.strptime(_ANCHOR, "%Y-%m-%d").date()
    return float((d - a).days)


def _mk_cfg(puwld_settings=PUWLD_ON):
    cfg = MagicMock()
    cfg.get_computed_boundary_formula_map.return_value = dict(FORMULA_MAP)
    cfg.get_mid_long_boundary_index_map.return_value = dict(INDEX_MAP)
    cfg.get_correction_index_map.return_value = dict(CORRECTION_MAP)
    cfg.get_puwld_correction_settings.return_value = dict(puwld_settings)
    return cfg


def _curve(base, day_offset=0.0):
    """唯一值充足的诊断曲线：base + 日偏移 + 逐时斜坡。"""
    return base + day_offset + np.arange(N, dtype=float)


def _base_curves():
    """公式分量曲线（全窗口）+ short_feature 物化值（仅窗口日）。

    预测日 puwld 披露异常（+8000）：前三天替代修正应将其无条件替代为
    D-1~D-3 预测均值，与当日原值无关。
    """
    curves = {}
    for day in ALL_DAYS:
        off = _off(day)
        curves[(A, day)] = _curve(60000.0, off)
        curves[(B, day)] = _curve(20000.0, off)
        curves[(P, day)] = _curve(5000.0, off)
        curves[(G, day)] = _curve(3000.0, off)
    curves[(P, D_P)] = _curve(5000.0, _off(D_P)) + 8000.0
    for day in WINDOW_DAYS:
        curves[(SHORT, day)] = _curve(32000.0, _off(day))
    return curves


def _run_recompute(curves, short_feature=SHORT, predict_date=D_P,
                   puwld_settings=PUWLD_ON):
    cfg = _mk_cfg(puwld_settings)
    with patch.object(sfr_mod, "get_config", return_value=cfg):
        return sfr_mod.recompute_short_feature_curves(
            curves, short_feature, predict_date,
        )


def _raw_formula(curves, day):
    """未修正公式的期望值：A - B - P - G（用当日原始分量）。"""
    return (
        np.asarray(curves[(A, day)], dtype=float)
        - np.asarray(curves[(B, day)], dtype=float)
        - np.asarray(curves[(P, day)], dtype=float)
        - np.asarray(curves[(G, day)], dtype=float)
    )


def _expected_corrected(curves, day, p_corr_curve):
    """修正后公式的期望值：A - B - p_corr_curve - G。"""
    return (
        np.asarray(curves[(A, day)], dtype=float)
        - np.asarray(curves[(B, day)], dtype=float)
        - np.asarray(p_corr_curve, dtype=float)
        - np.asarray(curves[(G, day)], dtype=float)
    )


def _mean3_curve(curves, target_day, history_days):
    """历史日预测曲线逐点均值（模拟前三天替代结果）。"""
    return np.nanmean(
        np.vstack([curves[(P, d)] for d in history_days]), axis=0,
    )


class TestRecomputeExtraCodes:

    def test_returns_only_formula_components(self):
        """实际披露指标不再参与修正，取数清单只含公式分量。"""
        cfg = _mk_cfg()
        with patch.object(sfr_mod, "get_config", return_value=cfg):
            codes = sfr_mod.recompute_extra_codes(SHORT)
        assert codes == [A, B, P, G]

    def test_not_computed_indicator_returns_empty(self):
        cfg = _mk_cfg()
        with patch.object(sfr_mod, "get_config", return_value=cfg):
            assert sfr_mod.recompute_extra_codes("ZJ_PU_other_a") == []


class TestRecomputeCurves:

    def test_mean3_forecast_replacement_applied(self):
        """窗口日 puwld 被 D-1~D-3 预测均值无条件替代（含披露异常的预测日）。"""
        curves = _base_curves()
        result = _run_recompute(curves)
        for day in WINDOW_DAYS:
            p_corr = _curve(5000.0, _off(day) - 2.0)  # mean(off-1, off-2, off-3)
            assert np.allclose(
                curves[(SHORT, day)], _expected_corrected(curves, day, p_corr))
        assert set(result) == set(WINDOW_DAYS)
        assert np.allclose(result[D_P], curves[(SHORT, D_P)])

    def test_replacement_ignores_abnormal_today_value(self):
        """预测日 puwld 异常（+8000）不影响修正结果——与当日原值无关。"""
        curves = _base_curves()
        assert curves[(P, D_P)].mean() > 12000.0   # 前置：异常披露
        _run_recompute(curves)
        p_corr = _curve(5000.0, _off(D_P) - 2.0)
        assert np.allclose(
            curves[(SHORT, D_P)], _expected_corrected(curves, D_P, p_corr))

    def test_puwld_disabled_uses_raw_formula(self):
        curves = _base_curves()
        _run_recompute(curves, puwld_settings=PUWLD_OFF)
        for day in WINDOW_DAYS:
            assert np.allclose(
                curves[(SHORT, day)], _raw_formula(curves, day))

    def test_all_history_missing_degenerates_to_raw(self):
        """前三天预测曲线全缺 → 该日修正退化为原公式（当日原值兜底）。"""
        curves = _base_curves()
        for day in ALL_DAYS:
            if day != D_P:
                del curves[(P, day)]
        result = _run_recompute(curves)
        # D3/D2/D1 的 puwld 当日曲线也被删 → 保留原 short_feature 曲线；
        # D_P 历史全缺 → 无可用历史 → 当日原曲线（即原公式）。
        for day in (D3, D2, D1):
            assert np.array_equal(
                curves[(SHORT, day)], _curve(32000.0, _off(day)))
        assert np.allclose(
            curves[(SHORT, D_P)], _raw_formula(curves, D_P))
        assert set(result) == {D_P}

    def test_partial_history_uses_available_days(self):
        """3 天历史仅部分可用 → 有几天用几天（逐点均值）。"""
        curves = _base_curves()
        del curves[(P, D2)]
        result = _run_recompute(curves)
        # D3: [H3,H2,H1] → off-2；D2: puwld 当日缺失 → 原曲线保留；
        # D1: [D2缺,D3(4),H3(3)] → 3.5；D_P: [D1(6),D2缺,D3(4)] → 5.0
        p_off = {D3: _off(D3) - 2.0, D1: 3.5, D_P: 5.0}
        for day, off in p_off.items():
            p_corr = _curve(5000.0, off)
            assert np.allclose(
                curves[(SHORT, day)], _expected_corrected(curves, day, p_corr))
        assert np.array_equal(
            curves[(SHORT, D2)], _curve(32000.0, _off(D2)))
        assert set(result) == {D3, D1, D_P}

    def test_shape_mismatched_history_skipped(self):
        """历史预测曲线长度不一致 → 剔除该日；全部剔除 → 原公式。"""
        curves = _base_curves()
        for day in ALL_DAYS:
            if day != D_P:
                curves[(P, day)] = np.append(curves[(P, day)], 99.0)
        result = _run_recompute(curves)
        # D3/D2/D1 自身 puwld 长度 5≠4 → 保留原曲线；D_P 历史全被剔除
        # → 无可用历史 → 原公式。
        for day in (D3, D2, D1):
            assert np.array_equal(
                curves[(SHORT, day)], _curve(32000.0, _off(day)))
        assert np.allclose(
            curves[(SHORT, D_P)], _raw_formula(curves, D_P))
        assert set(result) == {D_P}

    def test_nan_history_points_fill_from_today(self):
        """历史曲线 NaN 点逐点回填当日原值（不污染逐点均值）。"""
        curves = _base_curves()
        p1 = curves[(P, D1)].copy()
        p1[0] = np.nan
        curves[(P, D1)] = p1
        _run_recompute(curves)
        mean3 = _mean3_curve(curves, D_P, (D1, D2, D3))   # idx0=nan→nanmean 跳过
        today = curves[(P, D_P)]
        expected_p = np.where(np.isfinite(mean3), mean3, today)
        assert np.allclose(
            curves[(SHORT, D_P)], _expected_corrected(curves, D_P, expected_p))

    def test_missing_component_on_predict_day_substituted_by_mean3(self):
        """预测日子指标缺失 → 前三天预测均值替代，重算照常完成。"""
        curves = _base_curves()
        del curves[(G, D_P)]
        result = _run_recompute(curves)
        # G 替代值 = mean(G[D1],G[D2],G[D3])，线性斜坡 → _off(D_P)-2
        g_corr = _curve(3000.0, _off(D_P) - 2.0)
        expected = (
            np.asarray(curves[(A, D_P)], dtype=float)
            - np.asarray(curves[(B, D_P)], dtype=float)
            - _mean3_curve(curves, D_P, (D1, D2, D3))
            - g_corr
        )
        assert D_P in result
        assert np.allclose(curves[(SHORT, D_P)], expected)
        # 历史日照常重算（G 历史日曲线仍在）
        p_corr = _curve(5000.0, _off(D1) - 2.0)
        assert np.allclose(
            curves[(SHORT, D1)], _expected_corrected(curves, D1, p_corr))

    def test_missing_component_without_history_keeps_original(self):
        """预测日子指标缺失且无历史预测曲线 → 替代不可用，保留原曲线。"""
        curves = _base_curves()
        for day in ALL_DAYS:
            curves.pop((G, day), None)
        result = _run_recompute(curves)
        # 全部窗口日 G 缺失 → 逐一保留原曲线，重算整体空转
        for day in WINDOW_DAYS:
            assert np.array_equal(
                curves[(SHORT, day)], _curve(32000.0, _off(day)))
        assert result == {}

    def test_short_feature_not_in_formula_noop(self):
        curves = _base_curves()
        snapshot = {k: v.copy() for k, v in curves.items()}
        result = _run_recompute(curves, short_feature="ZJ_PU_unknown_a")
        assert result == {}
        for key, val in curves.items():
            assert np.array_equal(val, snapshot[key])

    def test_shape_mismatch_on_predict_day_substituted(self):
        """预测日分量长度不一致 → 前三天预测均值替代，重算照常完成。"""
        curves = _base_curves()
        curves[(A, D_P)] = np.append(curves[(A, D_P)], 1.0)   # 长度 N+1
        result = _run_recompute(curves)
        a_corr = _curve(60000.0, _off(D_P) - 2.0)
        expected = (
            a_corr
            - np.asarray(curves[(B, D_P)], dtype=float)
            - _mean3_curve(curves, D_P, (D1, D2, D3))
            - np.asarray(curves[(G, D_P)], dtype=float)
        )
        assert D_P in result
        assert np.allclose(curves[(SHORT, D_P)], expected)

    def test_shape_mismatch_on_history_day_keeps_original(self):
        """历史日分量长度不一致 → 该日保留原曲线（不引入替代值）。"""
        curves = _base_curves()
        curves[(A, D1)] = np.append(curves[(A, D1)], 1.0)     # 长度 N+1
        result = _run_recompute(curves)
        assert D1 not in result
        assert np.array_equal(
            curves[(SHORT, D1)], _curve(32000.0, _off(D1)))

    def test_correction_target_without_mapping_warns_and_uses_raw(self):
        """[puwld_correction] 开启但 [correction_index_map] 无匹配 key → 原公式。"""
        cfg = _mk_cfg()
        cfg.get_correction_index_map.return_value = {}
        curves = _base_curves()
        with patch.object(sfr_mod, "get_config", return_value=cfg):
            sfr_mod.recompute_short_feature_curves(curves, SHORT, D_P)
        for day in WINDOW_DAYS:
            assert np.allclose(
                curves[(SHORT, day)], _raw_formula(curves, day))


PUWLD_DET = {
    "enabled": True,
    "target_like": "puwld",
    "day_median_min": 12000.0,
    "load_ratio_min": 0.15,
    "stuck_unique_ratio": 0.5,
}


class TestPuwldAnomalyGated:
    """检测阈值可用时：正常日保留当日曲线，异常日才前三天均值替代。"""

    def _det_curves(self):
        curves = {}
        for day in ALL_DAYS:
            off = _off(day)
            curves[(A, day)] = _curve(60000.0, off)
            curves[(B, day)] = _curve(20000.0, off)
            curves[(P, day)] = _curve(25000.0, off)   # 正常 puwld 预测
            curves[(G, day)] = _curve(3000.0, off)
        for day in WINDOW_DAYS:
            curves[(SHORT, day)] = _curve(32000.0, _off(day))
        return curves

    def test_normal_predict_day_kept(self):
        """预测日 puwld 未检出异常 → 保留当日曲线（不误伤）。"""
        curves = self._det_curves()
        result = _run_recompute(curves, puwld_settings=PUWLD_DET)
        for day in WINDOW_DAYS:
            assert np.allclose(
                curves[(SHORT, day)], _raw_formula(curves, day))
        assert set(result) == set(WINDOW_DAYS)

    def test_stuck_predict_day_replaced_by_normal_sources(self):
        """预测日卡值塌陷 → 用正常历史日（D-1~D-3）预测均值替代。"""
        curves = self._det_curves()
        curves[(P, D_P)] = np.full(N, 2200.0)
        result = _run_recompute(curves, puwld_settings=PUWLD_DET)
        p_corr = _curve(25000.0, _off(D_P) - 2.0)   # mean(D1,D2,D3)
        assert np.allclose(
            curves[(SHORT, D_P)], _expected_corrected(curves, D_P, p_corr))
        assert D_P in result

    def test_anomalous_source_excluded_from_mean3(self):
        """均值源剔除异常历史日，阻断异常传播。"""
        curves = self._det_curves()
        curves[(P, D_P)] = np.full(N, 2200.0)
        curves[(P, D2)] = np.full(N, 2200.0)        # 源异常 → 剔除
        curves[(P, D1)] = _curve(30000.0, _off(D1))
        result = _run_recompute(curves, puwld_settings=PUWLD_DET)
        # D_P 源只剩 D1(30000)/D3(25000) → 27500；若 D2 未剔除则是 19066
        p_corr = _curve(27500.0, _off(D_P) - 2.0)
        assert np.allclose(
            curves[(SHORT, D_P)], _expected_corrected(curves, D_P, p_corr))
        # D2 自身异常 → 自身被替代（其源 D3/H3/H2 正常）
        p2 = _curve(25000.0, _off(D2) - 2.0)
        assert np.allclose(
            curves[(SHORT, D2)], _expected_corrected(curves, D2, p2))


class TestConfigSwitchParsing:
    """[long_short_fusion] recompute_short_feature 解析契约（config 层）。"""

    CONFIG_INI = """\
[database]
host = h
port = 1
database = d
schema = s
user = u
password = p

[province]
active = tst
"""

    def _install(self, tmp_path, monkeypatch, fusion_section):
        import src.common.config as config_module

        provinces_dir = tmp_path / "config" / "provinces"
        provinces_dir.mkdir(parents=True, exist_ok=True)
        (tmp_path / "config.ini").write_text(self.CONFIG_INI, encoding="utf-8")
        (provinces_dir / "tst.ini").write_text(fusion_section, encoding="utf-8")
        monkeypatch.setattr(config_module, "PROJECT_ROOT", str(tmp_path))
        monkeypatch.setattr(
            config_module, "CONFIG_INI_PATH", str(tmp_path / "config.ini")
        )
        config_module.Config._instance = None

    def test_illegal_value_raises_value_error(self, tmp_path, monkeypatch):
        self._install(tmp_path, monkeypatch, """\
[long_short_fusion]
enabled = true
short_feature = X
recompute_short_feature = maybe
""")
        from src.common.config import get_config

        with pytest.raises(ValueError, match="recompute_short_feature"):
            get_config().get_long_short_fusion_settings()

    def test_valid_values_and_default(self, tmp_path, monkeypatch):
        self._install(tmp_path, monkeypatch, """\
[long_short_fusion]
enabled = true
short_feature = X
recompute_short_feature = true
""")
        from src.common.config import get_config

        assert get_config().get_long_short_fusion_settings()[
            "recompute_short_feature"] is True

    def test_missing_key_defaults_false(self, tmp_path, monkeypatch):
        self._install(tmp_path, monkeypatch, """\
[long_short_fusion]
enabled = true
short_feature = X
""")
        from src.common.config import get_config

        assert get_config().get_long_short_fusion_settings()[
            "recompute_short_feature"] is False
