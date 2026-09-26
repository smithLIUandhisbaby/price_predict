# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.long_term.boundary_predictor``."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.modeling.long_term import boundary_predictor as bp_mod
from src.modeling.long_term.boundary_methods import BoundaryPrediction


class TestRunBoundaryPrediction:
    """DB-heavy runner tests using mocks."""

    def _patched_run(self, feature_codes=None, dry_run=False):
        """Run with all DB hooks mocked; return (result, captured)."""
        if feature_codes is None:
            feature_codes = ["ZJ_PU_djycjjkj_a", "ZJ_PU_feat2_a"]
        captured = {"flushed_rows": [], "latest_cutoffs": [], "history_cutoffs": [], "methods": []}

        def fake_model_config(conn, mid):
            return {"target_code": "ZJ_PU_target_a", "type": "day"}

        def fake_feature_list(conn, mid):
            return feature_codes

        def fake_base_params(conn, mid):
            return {"point": "96"}

        def fake_latest_value(conn, code, cutoff, data_cols):
            captured["latest_cutoffs"].append(cutoff)
            row = {"index_code": code, "data_date": "2026-05-20"}
            for c in data_cols:
                row[c] = 100.0
            return pd.Series(row)

        def fake_history(conn, code, cutoff, lookback_days, data_cols):
            captured["history_cutoffs"].append(cutoff)
            rows = []
            for i in range(3):
                row = {"index_code": code, "data_date": f"2026-05-{20+i:02d}", "data_point": 96}
                for c in data_cols:
                    row[c] = 10.0 + i
                rows.append(row)
            return pd.DataFrame(rows)

        def fake_compute(history, target, data_cols, method, fallback, forward_day=0):
            captured["methods"].append((method, fallback, forward_day))
            return BoundaryPrediction(curve=np.full(len(data_cols), 12.0), method_used=method)

        def fake_flush(conn, mid, rows):
            captured["flushed_rows"].extend(rows)

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_boundary_required_groups.return_value = [
            "djycjjkj", "puxtfhyc", "pugfzclyc", "pufdzclyc", "puwld",
        ]
        cfg.get_mid_long_boundary_index_map.return_value = {
            "djycjjkj": "ZJ_PU_djycjjkj_a",
            "puxtfhyc": "ZJ_PU_puxtfhyc_a",
            "pugfzclyc": "ZJ_PU_pugfzclyc_a",
            "pufdzclyc": "ZJ_PU_pufdzclyc_a",
            "puwld": "ZJ_PU_puwld_a",
        }
        cfg.get_mid_long_boundary_method_map.return_value = {
            "djycjjkj": "mean3",
            "puxtfhyc": "mean3",
            "pugfzclyc": "mean3",
            "pufdzclyc": "mean3",
            "puwld": "mean7",
        }
        cfg.get_mid_long_boundary_fallback_method_map.return_value = {
            "djycjjkj": "median7",
            "puxtfhyc": "same_weekday_or_mean7",
            "pugfzclyc": "mean7",
            "pufdzclyc": "mean7",
            "puwld": "mean3",
        }

        with patch.object(bp_mod, "get_config", return_value=cfg), \
             patch.object(bp_mod, "get_connection") as mconn, \
             patch.object(bp_mod, "_read_model_config", side_effect=fake_model_config), \
             patch.object(bp_mod, "_read_feature_list", side_effect=fake_feature_list), \
             patch.object(bp_mod, "_read_base_params", side_effect=fake_base_params), \
             patch.object(bp_mod, "_load_latest_value_up_to", side_effect=fake_latest_value), \
             patch.object(bp_mod, "load_history_rows", side_effect=fake_history), \
             patch.object(bp_mod, "compute_boundary_curve", side_effect=fake_compute), \
             patch.object(bp_mod, "_flush_boundary_rows", side_effect=fake_flush):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = bp_mod.run_boundary_prediction(
                model_id=42, predict_date="2026-05-23", dry_run=dry_run,
            )
        return result, captured

    def test_success_writes_independent_and_compat_rows(self):
        """1 configured + 1 compatibility feature × 6 days = 12 rows."""
        result, captured = self._patched_run()
        assert result == {"status": "success", "errorMsg": ""}
        assert len(captured["flushed_rows"]) == 12

    def test_dry_run_skips_writes(self):
        result, captured = self._patched_run(dry_run=True)
        assert result["status"] == "success"
        assert captured["flushed_rows"] == []

    def test_writes_target_dates_d2_to_d7(self):
        _, captured = self._patched_run()
        dates = sorted(set(r["data_date"] for r in captured["flushed_rows"]))
        assert dates == [
            "2026-05-25", "2026-05-26", "2026-05-27",
            "2026-05-28", "2026-05-29", "2026-05-30",
        ]

    def test_writes_all_feature_codes(self):
        _, captured = self._patched_run(feature_codes=["ZJ_PU_djycjjkj_a", "A", "B"])
        codes = sorted(set(r["index_code"] for r in captured["flushed_rows"]))
        assert codes == ["A", "B", "ZJ_PU_djycjjkj_a"]

    def test_predict_date_is_trigger_date(self):
        _, captured = self._patched_run()
        for r in captured["flushed_rows"]:
            assert r["predict_date"] == "2026-05-23"

    def test_history_cutoff_is_trigger_date_not_target_for_both_paths(self):
        result, captured = self._patched_run()
        assert result["status"] == "success"
        # 6 independent calls and 6 compatibility calls, all capped at D.
        assert captured["history_cutoffs"] == ["2026-05-23"] * 6
        assert captured["latest_cutoffs"] == ["2026-05-23"] * 6

    def test_puwld_uses_mean7_by_default(self):
        result, captured = self._patched_run(feature_codes=["ZJ_PU_puwld_a"])
        assert result["status"] == "success"
        assert all(m[0] == "mean7" for m in captured["methods"])

    def test_no_features_fails(self):
        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        with patch.object(bp_mod, "get_config", return_value=cfg), \
             patch.object(bp_mod, "get_connection") as mconn, \
             patch.object(bp_mod, "_read_model_config", return_value={"target_code": "t", "type": "day"}), \
             patch.object(bp_mod, "_read_feature_list", return_value=[]):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = bp_mod.run_boundary_prediction(42, "2026-05-23")
        assert result["status"] == "failed"

    def test_all_missing_data_fails(self):
        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_boundary_required_groups.return_value = [
            "djycjjkj", "puxtfhyc", "pugfzclyc", "pufdzclyc", "puwld",
        ]
        cfg.get_mid_long_boundary_index_map.return_value = {
            "djycjjkj": "ZJ_PU_djycjjkj_a",
            "puxtfhyc": "ZJ_PU_puxtfhyc_a",
            "pugfzclyc": "ZJ_PU_pugfzclyc_a",
            "pufdzclyc": "ZJ_PU_pufdzclyc_a",
            "puwld": "ZJ_PU_puwld_a",
        }
        cfg.get_mid_long_boundary_method_map.return_value = {"djycjjkj": "mean3"}
        cfg.get_mid_long_boundary_fallback_method_map.return_value = {"djycjjkj": "median7"}
        with patch.object(bp_mod, "get_config", return_value=cfg), \
             patch.object(bp_mod, "get_connection") as mconn, \
             patch.object(bp_mod, "_read_model_config", return_value={"target_code": "t", "type": "day"}), \
             patch.object(bp_mod, "_read_feature_list", return_value=["A"]), \
             patch.object(bp_mod, "_read_base_params", return_value={"point": "96"}), \
             patch.object(bp_mod, "_load_latest_value_up_to", return_value=None):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = bp_mod.run_boundary_prediction(42, "2026-05-23")
        assert result["status"] == "failed"
        assert "历史数据" in result["errorMsg"]
