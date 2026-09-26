# -*- coding: utf-8 -*-
"""Tests for the puwld branch in ``src.modeling.correction.runner``.

分支路由契约：异常日走模型、正常日走 stat_mean3、模型路径失败回退
stat_mean3、配置关闭时零介入、dry_run 不写库。
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.db.data_rules import get_all_columns
from src.modeling.correction import runner as runner_mod

DATA_COLS = get_all_columns()
N = len(DATA_COLS)

PUWLD_SETTINGS = {
    "enabled": True,
    "target_like": "puwld",
    "feature_likes": ["puxtfhyc", "pugfzclyc"],
    "day_median_min": 12000.0,
    "load_ratio_min": 0.15,
    "stuck_unique_ratio": 0.5,
    "train_lookback_days": 540,
    "min_train_days": 60,
}

FEATURE_MAP = {"puxtfhyc": "ZJ_PU_puxtfhyc_a", "pugfzclyc": "ZJ_PU_pugfzclyc_a"}


def _normal_curve(base=23000.0):
    return base + np.arange(N, dtype=float) * 10.0     # 唯一值充足、>12000


def _anomalous_curve():
    return np.full(N, 2200.0)                          # P1 卡值平台


class _FakeModel:
    """predict 恒返回 20000 的假修正模型。"""

    def predict(self, frame):
        return np.full(len(frame), 20000.0)


class TestPuwldBranch:

    def _run(
        self,
        puwld_today,
        settings=PUWLD_SETTINGS,
        fake_model=None,
        dry_run=False,
    ):
        """mock 全部 DB 钩子跑 run_boundary_correction，返回 (result, captured)。

        映射只含 puwld 一对；forecast 历史日返回正常曲线、actual 返回
        正常曲线+10 → stat_mean3 路径的修正结果 = today + 10。
        """
        captured = {"writes": [], "ensure_calls": []}

        def fake_load_row(conn, code, date, data_cols):
            if "puwld" in code:
                if date == "2026-06-25":
                    return puwld_today.copy()
                return _normal_curve()                  # 历史日前预测
            if code == "ZJ_PU_pusjwld_a":
                return _normal_curve() + 10.0           # 历史实际值
            if "puxtfhyc" in code:
                return np.full(N, 66000.0)              # 同日负荷特征
            return np.full(N, 5000.0)                   # 其它特征

        def fake_ensure_model(conn, target_code, feature_code_map, data_cols,
                              settings, predict_date, dry_run=False):
            captured["ensure_calls"].append({
                "target_code": target_code, "dry_run": dry_run,
            })
            return fake_model

        def fake_delete_and_insert(conn, df, table, where):
            captured["writes"].append({"df": df, "where": where})

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_correction_index_map.return_value = {
            "ZJ_PU_puwld_a": "ZJ_PU_pusjwld_a",
        }
        cfg.get_puwld_correction_settings.return_value = settings

        with patch.object(runner_mod, "get_config", return_value=cfg), \
             patch.object(runner_mod, "get_connection") as mconn, \
             patch.object(runner_mod, "_read_model_type", return_value="day"), \
             patch.object(runner_mod, "_read_base_params", return_value={"point": "96"}), \
             patch.object(runner_mod, "_load_row", side_effect=fake_load_row), \
             patch.object(runner_mod, "resolve_index_codes_by_like",
                          return_value=FEATURE_MAP), \
             patch.object(runner_mod, "ensure_model", side_effect=fake_ensure_model), \
             patch.object(runner_mod, "delete_and_insert",
                          side_effect=fake_delete_and_insert):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = runner_mod.run_boundary_correction(
                model_id=42, predict_date="2026-06-25", dry_run=dry_run,
            )
        return result, captured

    # ------------------------------------------------------------------
    # 路由
    # ------------------------------------------------------------------

    def test_anomalous_day_uses_model(self):
        result, captured = self._run(_anomalous_curve(), fake_model=_FakeModel())
        assert result["status"] == "success"
        assert len(captured["writes"]) == 1
        row = captured["writes"][0]["df"].iloc[0]
        # 全天卡值 → mask 全命中 → 全部点被模型值 20000 替换
        assert row["data0015"] == pytest.approx(20000.0)
        assert row["data2400"] == pytest.approx(20000.0)
        assert captured["ensure_calls"][0]["target_code"] == "ZJ_PU_puwld_a"

    def test_normal_day_uses_stat_mean3(self):
        today = _normal_curve()
        result, captured = self._run(today, fake_model=_FakeModel())
        assert result["status"] == "success"
        # 未检出异常 → 不训练/加载模型
        assert captured["ensure_calls"] == []
        row = captured["writes"][0]["df"].iloc[0]
        # stat_mean3: 历史误差 = +10 → corrected = today + 10
        assert row["data0015"] == pytest.approx(today[0] + 10.0)

    def test_model_unavailable_falls_back_to_stat_mean3(self):
        """ensure_model 返回 None → 回退 stat_mean3 且不失败。

        异常历史日会被 history_filter 剔除 — 此处历史日前预测为正常
        曲线，不受影响，误差仍为 +10。
        """
        today = _anomalous_curve()
        result, captured = self._run(today, fake_model=None)
        assert result["status"] == "success"
        assert len(captured["ensure_calls"]) == 1
        row = captured["writes"][0]["df"].iloc[0]
        assert row["data0015"] == pytest.approx(today[0] + 10.0)

    def test_disabled_settings_never_touch_model_path(self):
        settings = dict(PUWLD_SETTINGS, enabled=False)
        result, captured = self._run(
            _anomalous_curve(), settings=settings, fake_model=_FakeModel(),
        )
        assert result["status"] == "success"
        assert captured["ensure_calls"] == []

    def test_half_day_anomaly_keeps_normal_points(self):
        today = _normal_curve()
        today[24:88] = 1500.0                          # P4 半日塌陷
        result, captured = self._run(today, fake_model=_FakeModel())
        assert result["status"] == "success"
        row = captured["writes"][0]["df"].iloc[0]
        assert row["data0015"] == pytest.approx(today[0])       # 正常点保留
        assert row[DATA_COLS[30]] == pytest.approx(20000.0)     # 塌陷点被替换

    def test_model_prediction_clipped_at_zero(self):
        class _NegModel:
            def predict(self, frame):
                return np.full(len(frame), -500.0)

        result, captured = self._run(_anomalous_curve(), fake_model=_NegModel())
        row = captured["writes"][0]["df"].iloc[0]
        assert row["data0015"] == pytest.approx(0.0)

    # ------------------------------------------------------------------
    # dry-run 契约
    # ------------------------------------------------------------------

    def test_dry_run_no_writes_and_flag_propagated(self):
        result, captured = self._run(
            _anomalous_curve(), fake_model=_FakeModel(), dry_run=True,
        )
        assert result["status"] == "success"
        assert captured["writes"] == []
        assert captured["ensure_calls"][0]["dry_run"] is True

    # ------------------------------------------------------------------
    # 历史日过滤 (stat_mean3 回退时剔除塌陷历史日)
    # ------------------------------------------------------------------

    def test_history_filter_drops_anomalous_history_days(self):
        """历史日前预测全部为卡值曲线 → 全部剔除 → 无可用历史。

        契约（防假修正）：全部历史日被剔除时本对被跳过、不写库、
        整体 failed — 绝不把预测原值的拷贝写成 correction_type=2 行。
        （写原值行与不写行对 predictor 的输入矩阵等效，但库中会
        留下"已修正"的假象。）
        """
        captured = {"writes": []}
        today = _anomalous_curve()

        def fake_load_row(conn, code, date, data_cols):
            if "puwld" in code and date == "2026-06-25":
                return today.copy()
            if "puwld" in code:
                return _anomalous_curve()               # 塌陷的历史日前预测
            if code == "ZJ_PU_pusjwld_a":
                return _normal_curve() + 10.0
            if "puxtfhyc" in code:
                return np.full(N, 66000.0)
            return np.full(N, 5000.0)

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_correction_index_map.return_value = {
            "ZJ_PU_puwld_a": "ZJ_PU_pusjwld_a",
        }
        cfg.get_puwld_correction_settings.return_value = PUWLD_SETTINGS

        with patch.object(runner_mod, "get_config", return_value=cfg), \
             patch.object(runner_mod, "get_connection") as mconn, \
             patch.object(runner_mod, "_read_model_type", return_value="day"), \
             patch.object(runner_mod, "_read_base_params", return_value={"point": "96"}), \
             patch.object(runner_mod, "_load_row", side_effect=fake_load_row), \
             patch.object(runner_mod, "resolve_index_codes_by_like",
                          return_value=FEATURE_MAP), \
             patch.object(runner_mod, "ensure_model", return_value=None), \
             patch.object(runner_mod, "delete_and_insert",
                          side_effect=lambda conn, df, table, where:
                          captured["writes"].append({"df": df})):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = runner_mod.run_boundary_correction(42, "2026-06-25")

        assert result["status"] == "failed"
        assert "历史" in result["errorMsg"]
        assert captured["writes"] == []
