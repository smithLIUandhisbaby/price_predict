# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.long_term.long_predictor``."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.modeling.long_term import long_predictor as lp_mod
from src.serving import common as common_mod


class TestRunLongPredict:
    """DB-heavy runner tests using mocks."""

    def _make_boundary_df(self, feature_codes, target_date, data_cols):
        """Create a fake boundary DataFrame."""
        rows = []
        for code in feature_codes:
            row = {"index_code": code, "data_date": target_date}
            for c in data_cols:
                row[c] = 100.0
            rows.append(row)
        return pd.DataFrame(rows)

    def _patched_run(self, feature_codes=None, dry_run=False):
        if feature_codes is None:
            feature_codes = ["ZJ_PU_feat1_a", "ZJ_PU_feat2_a"]
        captured = {"writes": [], "predicts": 0}

        def fake_boundary(conn, mid, date, dp):
            from src.db.data_rules import get_relevant_data_columns
            data_cols = get_relevant_data_columns(dp)
            return self._make_boundary_df(feature_codes, date, data_cols)

        def fake_raw(conn, codes, date, dp):
            return pd.DataFrame()

        class FakeModel:
            def predict(self, X):
                captured["predicts"] += 1
                return np.full(X.shape[0], 42.0)

        def fake_write(conn, mid, algo, date, y_pred, **kwargs):
            captured["writes"].append({"data_date": date, "n_points": len(y_pred)})

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}

        with patch.object(lp_mod, "get_config", return_value=cfg), \
             patch.object(lp_mod, "get_connection") as mconn, \
             patch.object(lp_mod, "load_model", return_value=FakeModel()), \
             patch.object(lp_mod, "load_model_config", side_effect=lambda conn, mid: {"target_code": "ZJ_PU_target_a", "time_slots": [], "type": "day"}), \
             patch.object(lp_mod, "load_feature_list", side_effect=lambda conn, mid, **kw: feature_codes), \
             patch.object(lp_mod, "load_base_params", side_effect=lambda conn, mid: {"point": "96"}), \
             patch.object(lp_mod, "_probe_target_row_data_point", return_value=96), \
             patch.object(lp_mod, "_load_boundary_overrides", side_effect=fake_boundary), \
             patch.object(lp_mod, "_load_raw_data", side_effect=fake_raw), \
             patch.object(lp_mod, "_write_long_result", side_effect=fake_write):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = lp_mod.run_long_predict(
                model_id=42, algorithm=1, predict_date="2026-05-23",
                dry_run=dry_run,
            )
        return result, captured

    def test_success_predicts_6_days(self):
        result, captured = self._patched_run()
        assert result == {"status": "success", "errorMsg": ""}
        assert len(captured["writes"]) == 6
        assert captured["predicts"] == 6

    def test_dry_run_skips_writes_and_predicts(self):
        result, captured = self._patched_run(dry_run=True)
        assert result["status"] == "success"
        assert captured["writes"] == []
        assert captured["predicts"] == 0

    def test_d1_only_algorithms_rejected(self):
        """Runtime algorithms (7/-1) are D+1-only and rejected early."""
        for algo in (7, -1):
            result = lp_mod.run_long_predict(42, algo, "2026-05-23")
            assert result["status"] == "failed"
            assert "D+1 专属" in result["errorMsg"]

    def test_writes_target_dates(self):
        _, captured = self._patched_run()
        dates = sorted(w["data_date"] for w in captured["writes"])
        assert dates == [
            "2026-05-25", "2026-05-26", "2026-05-27",
            "2026-05-28", "2026-05-29", "2026-05-30",
        ]

    def test_no_boundary_skips_date(self):
        """If boundary is empty for a date, that date should be skipped."""
        written = []
        call_count = {"n": 0}

        def fake_boundary(conn, mid, date, dp):
            call_count["n"] += 1
            if date == "2026-05-27":
                return pd.DataFrame()
            from src.db.data_rules import get_relevant_data_columns
            data_cols = get_relevant_data_columns(dp)
            return self._make_boundary_df(["A", "B"], date, data_cols)

        def fake_write(conn, mid, algo, date, y_pred, **kwargs):
            written.append(date)

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}

        class FakeModel:
            def predict(self, X):
                return np.full(X.shape[0], 42.0)

        with patch.object(lp_mod, "get_config", return_value=cfg), \
             patch.object(lp_mod, "get_connection") as mconn, \
             patch.object(lp_mod, "load_model", return_value=FakeModel()), \
             patch.object(lp_mod, "load_model_config", return_value={"target_code": "t", "time_slots": [], "type": "day"}), \
             patch.object(lp_mod, "load_feature_list", return_value=["A", "B"]), \
             patch.object(lp_mod, "load_base_params", return_value={"point": "96"}), \
             patch.object(lp_mod, "_probe_target_row_data_point", return_value=96), \
             patch.object(lp_mod, "_load_boundary_overrides", side_effect=fake_boundary), \
             patch.object(lp_mod, "_load_raw_data", return_value=pd.DataFrame()), \
             patch.object(lp_mod, "_write_long_result", side_effect=fake_write):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = lp_mod.run_long_predict(42, 1, "2026-05-23")
        assert result["status"] == "success"
        assert call_count["n"] == 6
        assert len(written) == 5
        assert "2026-05-27" not in written

    def test_all_empty_boundaries_fails(self):
        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        with patch.object(lp_mod, "get_config", return_value=cfg), \
             patch.object(lp_mod, "get_connection") as mconn, \
             patch.object(lp_mod, "load_model", return_value=MagicMock()), \
             patch.object(lp_mod, "load_model_config", return_value={"target_code": "t", "time_slots": [], "type": "day"}), \
             patch.object(lp_mod, "load_feature_list", return_value=["A"]), \
             patch.object(lp_mod, "load_base_params", return_value={"point": "96"}), \
             patch.object(lp_mod, "_probe_target_row_data_point", return_value=96), \
             patch.object(lp_mod, "_load_boundary_overrides", return_value=pd.DataFrame()), \
             patch.object(lp_mod, "_write_long_result"):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = lp_mod.run_long_predict(42, 1, "2026-05-23")
        assert result["status"] == "failed"
        assert "边界条件" in result["errorMsg"]


class TestWriteLongIntervalResult:
    """Long-term interval writer must emit point/upper/lower rows."""

    def test_writes_three_confidence_rows(self):
        captured = {}

        def fake_dai(conn, df, table, where):
            captured["df"] = df
            captured["table"] = table
            captured["where"] = where

        y_pred = np.array([10.0, 20.0, 30.0])
        y_lower = np.array([8.0, 18.0, 28.0])
        y_upper = np.array([12.0, 22.0, 32.0])
        with patch.object(lp_mod, "delete_and_insert", side_effect=fake_dai):
            lp_mod._write_long_interval_result(
                conn=MagicMock(),
                model_id=42,
                algorithm=-1,
                target_date="2026-05-25",
                y_pred=y_pred,
                y_lower=y_lower,
                y_upper=y_upper,
                data_point=96,
            )
        assert len(captured["df"]) == 3
        assert captured["df"]["confidence_type"].tolist() == [1, 2, 3]
        assert "confidence_type" not in captured["where"]
        assert "data_date = '2026-05-25'" in captured["where"]
        assert captured["df"].iloc[0]["data0015"] == 10.0
        assert captured["df"].iloc[1]["data0015"] == 12.0
        assert captured["df"].iloc[2]["data0015"] == 8.0


class TestRunLongPredictIntervalModel:
    """Interval-capable models should write confidence_type 1/2/3."""

    def test_interval_model_writes_six_days_of_confidence_rows(self):
        feature_codes = ["A", "B"]
        captured = {"writes": [], "interval_calls": 0}

        def fake_boundary(conn, mid, date, dp):
            from src.db.data_rules import get_relevant_data_columns
            rows = []
            for code in feature_codes:
                row = {"index_code": code, "data_date": date}
                for c in get_relevant_data_columns(dp):
                    row[c] = 100.0
                rows.append(row)
            return pd.DataFrame(rows)

        class FakeIntervalModel:
            def predict_interval(self, X):
                captured["interval_calls"] += 1
                n = X.shape[0]
                return (
                    np.full(n, 10.0),
                    np.full(n, 8.0),
                    np.full(n, 12.0),
                )

        def fake_write_interval(conn, mid, algo, date, y_pred, y_lower, y_upper, **kwargs):
            captured["writes"].append({
                "data_date": date,
                "point": y_pred.copy(),
                "lower": y_lower.copy(),
                "upper": y_upper.copy(),
            })

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        with patch.object(lp_mod, "get_config", return_value=cfg), \
             patch.object(lp_mod, "get_connection") as mconn, \
             patch.object(lp_mod, "load_model", return_value=FakeIntervalModel()), \
             patch.object(lp_mod, "load_model_config", return_value={"target_code": "t", "time_slots": [], "type": "day"}), \
             patch.object(lp_mod, "load_feature_list", return_value=feature_codes), \
             patch.object(lp_mod, "load_base_params", return_value={"point": "96"}), \
             patch.object(lp_mod, "_probe_target_row_data_point", return_value=96), \
             patch.object(lp_mod, "_load_boundary_overrides", side_effect=fake_boundary), \
             patch.object(lp_mod, "_load_raw_data", return_value=pd.DataFrame()), \
             patch.object(lp_mod, "_write_long_interval_result", side_effect=fake_write_interval), \
             patch.object(lp_mod, "_write_long_result") as write_point:
            mconn.return_value.__enter__.return_value = MagicMock()
            result = lp_mod.run_long_predict(42, 4, "2026-05-23")
        assert result == {"status": "success", "errorMsg": ""}
        assert captured["interval_calls"] == 6
        assert len(captured["writes"]) == 6
        write_point.assert_not_called()


class TestRunLongPredictAlgorithm4Interval:
    """Algorithm 4 (plain LightGBM) should get residual-quantile intervals."""

    def _patched_run(self, algorithm=4, enabled=True, dry_run=False):
        feature_codes = ["A", "B"]
        captured = {
            "writes": [], "point_writes": 0, "estimates": 0, "predicts": 0,
        }

        def fake_boundary(conn, mid, date, dp):
            from src.db.data_rules import get_relevant_data_columns
            rows = []
            for code in feature_codes:
                row = {"index_code": code, "data_date": date}
                for c in get_relevant_data_columns(dp):
                    row[c] = 100.0
                rows.append(row)
            return pd.DataFrame(rows)

        class FakeModel:
            def predict(self, X):
                captured["predicts"] += 1
                return np.full(X.shape[0], 42.0)

        def fake_write_interval(conn, mid, algo, date, y_pred, y_lower, y_upper, **kwargs):
            captured["writes"].append({
                "data_date": date,
                "point": y_pred.copy(),
                "lower": y_lower.copy(),
                "upper": y_upper.copy(),
            })

        def fake_estimate(*args, **kwargs):
            captured["estimates"] += 1
            return np.array([-2.0, 2.0] * 10)

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_mid_long_interval_settings.return_value = {
            "enabled": enabled,
            "interval_quantiles": [0.05, 0.95],
            "replay_days": 30,
            "min_replay_days": 7,
            "allow_in_sample_fallback": False,
        }

        with patch.object(lp_mod, "get_config", return_value=cfg), \
             patch.object(lp_mod, "get_connection") as mconn, \
             patch.object(lp_mod, "load_model", return_value=FakeModel()), \
             patch.object(lp_mod, "load_model_config", return_value={"target_code": "t", "time_slots": [], "type": "day"}), \
             patch.object(lp_mod, "load_feature_list", return_value=feature_codes), \
             patch.object(lp_mod, "load_base_params", return_value={"point": "96"}), \
             patch.object(lp_mod, "_probe_target_row_data_point", return_value=96), \
             patch.object(lp_mod, "_load_boundary_overrides", side_effect=fake_boundary), \
             patch.object(lp_mod, "_load_raw_data", return_value=pd.DataFrame()), \
             patch.object(lp_mod, "estimate_residuals", side_effect=fake_estimate), \
             patch.object(lp_mod, "_write_long_interval_result", side_effect=fake_write_interval), \
             patch.object(lp_mod, "_write_long_result", side_effect=lambda *a, **k: captured.__setitem__("point_writes", captured["point_writes"] + 1)):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = lp_mod.run_long_predict(42, algorithm, "2026-05-23", dry_run=dry_run)
        return result, captured, cfg

    def test_algo4_writes_six_days_of_interval_rows(self):
        result, captured, cfg = self._patched_run()
        assert result == {"status": "success", "errorMsg": ""}
        assert len(captured["writes"]) == 6
        assert captured["point_writes"] == 0
        for write in captured["writes"]:
            np.testing.assert_array_equal(
                write["lower"], np.minimum(write["point"] - 2.0, write["point"]))
            np.testing.assert_array_equal(
                write["upper"], np.maximum(write["point"] + 2.0, write["point"]))

    def test_residuals_computed_once_outside_loop(self):
        _, captured, _ = self._patched_run()
        assert captured["estimates"] == 1
        assert captured["predicts"] == 6

    def test_non_algo4_stays_point_only(self):
        _, captured, cfg = self._patched_run(algorithm=1)
        assert captured["point_writes"] == 6
        assert len(captured["writes"]) == 0
        assert captured["estimates"] == 0
        cfg.get_mid_long_interval_settings.assert_not_called()

    def test_algo4_enabled_false_falls_back_to_point(self):
        _, captured, _ = self._patched_run(enabled=False)
        assert captured["point_writes"] == 6
        assert len(captured["writes"]) == 0
        assert captured["estimates"] == 0

    def test_dry_run_skips_residual_replay(self):
        _, captured, _ = self._patched_run(dry_run=True)
        assert captured["estimates"] == 0
        assert captured["predicts"] == 0


class TestLongPredictLoadModelDispatch:
    """load_model should use the shared algorithm factory."""

    def test_load_model_uses_factory_algorithm(self):
        fake_model = MagicMock()
        with patch.object(common_mod.os.path, "exists", return_value=True), \
             patch("src.modeling.models.create_model", return_value=fake_model) as create:
            model = common_mod.load_model(42, -1, "model")
        assert model is fake_model
        create.assert_called_once_with(-1)
        fake_model.load.assert_called_once()

    def test_load_model_missing_file_raises_before_factory(self):
        with patch.object(common_mod.os.path, "exists", return_value=False), \
             patch("src.modeling.models.create_model") as create:
            with pytest.raises(FileNotFoundError):
                common_mod.load_model(42, 2, "model")
        create.assert_not_called()
