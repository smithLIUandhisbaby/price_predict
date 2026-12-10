# -*- coding: utf-8 -*-
"""Tests for ``src.serving.predictor._write_predict_result``."""

from unittest.mock import MagicMock, patch

import numpy as np

from src.serving import predictor as predictor_mod


class TestWritePredictResult:
    """The writer must emit exactly one row tagged confidence_type=1.

    The Lasso layer is a point-estimate model; the ensemble layer is
    expected to fill in confidence_type=2/3 later.  See the docstring
    of ``_write_predict_result`` for the schema contract.
    """

    def _capture_df(self, data_point: int, data_type: int = 1):
        """Run the writer with delete_and_insert mocked; return captured df."""
        captured = {}

        def fake_dai(conn, df, table, where):
            captured["df"] = df
            captured["table"] = table
            captured["where"] = where

        y_pred = np.arange(data_point, dtype=float) + 100.0

        with patch.object(predictor_mod, "delete_and_insert", side_effect=fake_dai):
            predictor_mod._write_predict_result(
                conn=MagicMock(),
                model_id=42,
                algorithm=1,
                predict_date="2026-06-25",
                y_pred=y_pred,
                data_point=data_point,
                data_type=data_type,
            )
        return captured

    def test_writes_single_row(self):
        cap = self._capture_df(data_point=96)
        assert len(cap["df"]) == 1

    def test_row_has_confidence_type_1(self):
        cap = self._capture_df(data_point=96)
        row = cap["df"].iloc[0]
        assert int(row["confidence_type"]) == 1

    def test_row_has_data_type_default_1(self):
        """When data_type is not passed, default is 1 (original boundary)."""
        cap = self._capture_df(data_point=96)
        row = cap["df"].iloc[0]
        assert int(row["data_type"]) == 1

    def test_data_type_tracks_correction_type_2(self):
        cap = self._capture_df(data_point=96, data_type=2)
        row = cap["df"].iloc[0]
        assert int(row["data_type"]) == 2

    def test_data_type_tracks_correction_type_3(self):
        cap = self._capture_df(data_point=96, data_type=3)
        row = cap["df"].iloc[0]
        assert int(row["data_type"]) == 3

    def test_row_has_predict_date_today(self):
        """predict_date should be set to today's date (trigger date)."""
        import datetime
        today = datetime.date.today().strftime("%Y-%m-%d")
        cap = self._capture_df(data_point=96)
        row = cap["df"].iloc[0]
        assert str(row["predict_date"]) == today

    def test_where_excludes_confidence_type_but_includes_data_type(self):
        """Idempotency key must keep correction sources separate while
        still clearing ensemble confidence rows for the same source."""
        cap = self._capture_df(data_point=96, data_type=2)
        assert "confidence_type" not in cap["where"]
        assert "model_id = 42" in cap["where"]
        assert "algorithm = 1" in cap["where"]
        assert "data_date = '2026-06-25'" in cap["where"]
        assert "data_type = 2" in cap["where"]

    def test_predict_values_populated_96_point(self):
        cap = self._capture_df(data_point=96)
        row = cap["df"].iloc[0]
        assert row["data0015"] == 100.0
        assert row["data2400"] == 195.0  # 100 + 95

    def test_data_type_1_and_2_use_different_delete_scopes(self):
        """Normal prediction and auto-corrected prediction must coexist."""
        cap1 = self._capture_df(data_point=96, data_type=1)
        cap2 = self._capture_df(data_point=96, data_type=2)
        assert "data_type = 1" in cap1["where"]
        assert "data_type = 2" in cap2["where"]
        assert cap1["where"] != cap2["where"]

    def test_predict_values_populated_48_point(self):
        """48-point predictions land on every other detail column."""
        cap = self._capture_df(data_point=48)
        row = cap["df"].iloc[0]
        # mapping[0] = 1 -> detail_cols[1] = data0030
        assert row["data0030"] == 100.0
        # data0015 (detail_cols[0]) should NOT be set
        assert "data0015" not in row.index or row.get("data0015") is None or \
            (hasattr(row.get("data0015"), "__len__") is False
             and __import__("pandas").isna(row.get("data0015")))


class TestWritePredictIntervalResult:
    """Interval writer must emit point/upper/lower rows (fusion -1 path)."""

    def test_writes_three_confidence_rows(self):
        captured = {}

        def fake_dai(conn, df, table, where):
            captured["df"] = df
            captured["table"] = table
            captured["where"] = where

        y_pred = np.array([10.0, 20.0, 30.0])
        y_lower = np.array([8.0, 18.0, 28.0])
        y_upper = np.array([12.0, 22.0, 32.0])
        with patch.object(predictor_mod, "delete_and_insert", side_effect=fake_dai):
            predictor_mod._write_predict_interval_result(
                conn=MagicMock(),
                model_id=42,
                algorithm=-1,
                predict_date="2026-06-25",
                y_pred=y_pred,
                y_lower=y_lower,
                y_upper=y_upper,
                data_point=96,
                data_type=2,
            )
        assert len(captured["df"]) == 3
        assert captured["df"]["confidence_type"].tolist() == [1, 2, 3]
        assert captured["df"]["data_type"].tolist() == [2, 2, 2]
        assert "confidence_type" not in captured["where"]
        assert "data_type = 2" in captured["where"]
        assert captured["df"].iloc[0]["data0015"] == 10.0
        assert captured["df"].iloc[1]["data0015"] == 12.0
        assert captured["df"].iloc[2]["data0015"] == 8.0


class TestApplyCorrectionOverrides:
    """Verify that override rows replace matching `index_code`s and leave others alone."""

    def _frame(self, rows):
        import pandas as pd
        return pd.DataFrame(rows)

    def test_empty_overrides_passthrough(self):
        raw = self._frame([
            {"index_code": "djycjjkj", "data_date": "2026-06-25", "data0015": 1.0},
            {"index_code": "other",    "data_date": "2026-06-25", "data0015": 2.0},
        ])
        overrides = self._frame([])
        result = predictor_mod._apply_correction_overrides(raw, overrides)
        assert len(result) == 2

    def test_override_replaces_matching_index(self):
        raw = self._frame([
            {"index_code": "djycjjkj", "data_date": "2026-06-25", "data0015": 1.0},
            {"index_code": "other",    "data_date": "2026-06-25", "data0015": 2.0},
        ])
        overrides = self._frame([
            {"index_code": "djycjjkj", "data_date": "2026-06-25", "data0015": 99.0},
        ])
        result = predictor_mod._apply_correction_overrides(raw, overrides)
        assert len(result) == 2
        dj_row = result[result["index_code"] == "djycjjkj"].iloc[0]
        assert dj_row["data0015"] == 99.0
        # 'other' row was preserved
        other_row = result[result["index_code"] == "other"].iloc[0]
        assert other_row["data0015"] == 2.0

    def test_unrelated_overrides_added_separately(self):
        """Overrides for codes not in raw_df simply append (caller should
        pre-filter to mapping members, but we don't crash here)."""
        raw = self._frame([
            {"index_code": "other", "data_date": "2026-06-25", "data0015": 2.0},
        ])
        overrides = self._frame([
            {"index_code": "djycjjkj", "data_date": "2026-06-25", "data0015": 99.0},
        ])
        result = predictor_mod._apply_correction_overrides(raw, overrides)
        assert len(result) == 2


class TestRunPredictCorrectionType:
    """Verify input-arg validation and dayPrev downgrade behaviour."""

    def test_invalid_correction_type_returns_failed(self):
        result = predictor_mod.run_predict(
            model_id=1, algorithm=1, predict_date="2026-06-25",
            correction_type=99, dry_run=True,
        )
        assert result["status"] == "failed"
        assert "correction_type" in result["errorMsg"]

    def test_algo4_plain_model_stays_point_only(self):
        """D+1 algorithm 4 must stay point-only — intervals are D+2~D+7 only."""
        import pandas as pd

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_correction_index_map.return_value = {}

        class PlainModel:
            def predict(self, X):
                return np.full(X.shape[0], 10.0)

        raw_df = pd.DataFrame([
            {"index_code": "target", "data_date": "2026-06-25", "data0015": 1.0, "data0030": 2.0},
            {"index_code": "feat", "data_date": "2026-06-25", "data0015": 3.0, "data0030": 4.0},
        ])
        with patch.object(predictor_mod, "get_config", return_value=cfg), \
             patch.object(predictor_mod, "load_model", return_value=PlainModel()), \
             patch.object(predictor_mod, "get_connection") as mconn, \
             patch.object(predictor_mod, "load_base_params", return_value={"point": "96"}), \
             patch.object(predictor_mod, "load_model_config", return_value={"target_code": "target", "type": "day", "time_slots": []}), \
             patch.object(predictor_mod, "load_feature_list", return_value=["feat"]), \
             patch.object(predictor_mod, "_load_predict_data", return_value=raw_df), \
             patch.object(predictor_mod, "build_X_from_raw", return_value=np.ones((2, 1))), \
             patch.object(predictor_mod, "validate_predict_data"), \
             patch.object(predictor_mod, "_write_predict_result") as write_point, \
             patch.object(predictor_mod, "_write_predict_interval_result") as write_interval:
            mconn.return_value.__enter__.return_value = MagicMock()
            result = predictor_mod.run_predict(
                model_id=42, algorithm=4, predict_date="2026-06-25",
                dry_run=False,
            )
        assert result == {"status": "success", "errorMsg": ""}
        write_point.assert_called_once()
        write_interval.assert_not_called()

    def test_interval_model_writes_confidence_rows(self):
        import pandas as pd

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        model = MagicMock()
        model.predict_interval.return_value = (
            np.array([10.0, 20.0]),
            np.array([8.0, 18.0]),
            np.array([12.0, 22.0]),
        )
        raw_df = pd.DataFrame([
            {"index_code": "target", "data_date": "2026-06-25", "data0015": 1.0, "data0030": 2.0},
            {"index_code": "feat", "data_date": "2026-06-25", "data0015": 3.0, "data0030": 4.0},
        ])
        with patch.object(predictor_mod, "get_config", return_value=cfg), \
             patch.object(predictor_mod, "load_model", return_value=model), \
             patch.object(predictor_mod, "get_connection") as mconn, \
             patch.object(predictor_mod, "load_base_params", return_value={"point": "96"}), \
             patch.object(predictor_mod, "load_model_config", return_value={"target_code": "target", "type": "day", "time_slots": []}), \
             patch.object(predictor_mod, "load_feature_list", return_value=["feat"]), \
             patch.object(predictor_mod, "_load_predict_data", return_value=raw_df), \
             patch.object(predictor_mod, "build_X_from_raw", return_value=np.ones((2, 1))), \
             patch.object(predictor_mod, "validate_predict_data"), \
             patch.object(predictor_mod, "_write_predict_interval_result") as write_interval:
            mconn.return_value.__enter__.return_value = MagicMock()
            result = predictor_mod.run_predict(
                model_id=42, algorithm=4, predict_date="2026-06-25",
                correction_type=1, dry_run=False,
            )
        assert result == {"status": "success", "errorMsg": ""}
        model.predict_interval.assert_called_once()
        write_interval.assert_called_once()

    def _run_correction_case(self, model_type, correction_type):
        """Run run_predict with stubs; return (result, load_overrides, writer)."""
        import pandas as pd

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_correction_index_map.return_value = {}
        model = MagicMock()
        model.predict_interval.return_value = (
            np.array([10.0, 20.0]),
            np.array([8.0, 18.0]),
            np.array([12.0, 22.0]),
        )
        raw_df = pd.DataFrame([
            {"index_code": "target", "data_date": "2026-06-25", "data0015": 1.0, "data0030": 2.0},
            {"index_code": "feat", "data_date": "2026-06-25", "data0015": 3.0, "data0030": 4.0},
        ])
        overrides_df = pd.DataFrame([
            {"index_code": "target", "data_date": "2026-06-25", "data0015": 9.0, "data0030": 9.0},
        ])
        with patch.object(predictor_mod, "get_config", return_value=cfg), \
             patch.object(predictor_mod, "load_model", return_value=model), \
             patch.object(predictor_mod, "get_connection") as mconn, \
             patch.object(predictor_mod, "load_base_params", return_value={"point": "96"}), \
             patch.object(predictor_mod, "load_model_config",
                          return_value={"target_code": "target", "type": model_type, "time_slots": []}), \
             patch.object(predictor_mod, "load_feature_list", return_value=["feat"]), \
             patch.object(predictor_mod, "_load_predict_data", return_value=raw_df), \
             patch.object(predictor_mod, "_load_correction_overrides",
                          return_value=overrides_df) as load_overrides, \
             patch.object(predictor_mod, "_apply_correction_overrides", return_value=raw_df), \
             patch.object(predictor_mod, "build_X_from_raw", return_value=np.ones((2, 1))), \
             patch.object(predictor_mod, "validate_predict_data"), \
             patch.object(predictor_mod, "_write_predict_interval_result") as write_interval:
            mconn.return_value.__enter__.return_value = MagicMock()
            result = predictor_mod.run_predict(
                model_id=42, algorithm=4, predict_date="2026-06-25",
                correction_type=correction_type, dry_run=False,
            )
        return result, load_overrides, write_interval

    def test_day_model_keeps_manual_correction_type_3(self):
        """Real-time (day) models keep manual correction_type=3."""
        result, load_overrides, write_interval = self._run_correction_case("day", 3)
        assert result["status"] == "success"
        assert load_overrides.called
        assert load_overrides.call_args.args[3] == 3
        assert write_interval.call_args.kwargs["data_type"] == 3

    def test_dayprev_model_keeps_manual_correction_type_3(self):
        """Day-ahead (dayPrev) models also keep manual correction_type=3."""
        result, load_overrides, write_interval = self._run_correction_case("dayPrev", 3)
        assert result["status"] == "success"
        assert load_overrides.called
        assert load_overrides.call_args.args[3] == 3
        assert write_interval.call_args.kwargs["data_type"] == 3

    def test_dayprev_model_auto_correction_reads_downgraded_but_writes_type_2(self):
        """Day-ahead (dayPrev) models do NOT read auto correction features
        (downgraded read), but the persisted data_type must stay the original
        correction_type=2 so auto-corrected predictions occupy their own
        result slot and never overwrite normal (data_type=1) predictions."""
        result, load_overrides, write_interval = self._run_correction_case("dayPrev", 2)
        assert result["status"] == "success"
        assert not load_overrides.called
        assert write_interval.call_args.kwargs["data_type"] == 2


class TestLoadModelDispatch:
    """load_model should dispatch by algorithm via shared create_model."""

    def test_load_model_uses_factory_algorithm(self):
        from src.serving import common as common_mod
        fake_model = MagicMock()
        with patch.object(common_mod.os.path, "exists", return_value=True), \
             patch("src.modeling.models.create_model", return_value=fake_model) as create:
            model = common_mod.load_model(42, -1, "model")
        assert model is fake_model
        create.assert_called_once_with(-1)
        fake_model.load.assert_called_once()

    def test_load_model_missing_file_raises_before_factory(self):
        from src.serving import common as common_mod
        with patch.object(common_mod.os.path, "exists", return_value=False), \
             patch("src.modeling.models.create_model") as create:
            import pytest
            with pytest.raises(FileNotFoundError):
                common_mod.load_model(42, 2, "model")
        create.assert_not_called()
