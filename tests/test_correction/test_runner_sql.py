# -*- coding: utf-8 -*-
"""Tests for ``src.modeling.correction.runner``.

The runner is DB-heavy; here we mock the DB connection / queries and
verify the write contract (one row per index_code, correct idempotency
key, dayPrev short-circuit, etc.).
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.modeling.correction import runner as runner_mod


def _df_one_value_row(data_cols, value):
    """Return a one-row DataFrame for `_load_row` mock — `value` filled across cols."""
    return pd.DataFrame([{c: value for c in data_cols}])


class TestRunBoundaryCorrection:
    """End-to-end contract tests on `run_boundary_correction`."""

    def _patched_run(self, model_type="day", history_present=True, dry_run=False):
        """Run the function with all DB hooks mocked. Returns (result, captured)."""
        captured = {"writes": []}

        # ---------- model type ----------
        def fake_model_type(conn, mid):
            return model_type

        # ---------- base params + probe ----------
        def fake_base_params(conn, mid):
            return {"point": "96"}

        # ---------- per-row loader ----------
        # _load_row(conn, code, date, data_cols) is invoked many times.
        # Forecast codes return 100; actual codes return 110 → per-slot
        # error of +10 across all history days → corrected = 100 + 10 = 110.
        forecast_codes = {"djycjjkj", "puxtfhyc", "pugfzclyc", "pufdzclyc", "puwld"}

        def fake_load_row(conn, code, date, data_cols):
            if not history_present and date != "2026-06-25":
                return None
            if code in forecast_codes:
                return np.full(len(data_cols), 100.0)
            return np.full(len(data_cols), 110.0)

        # ---------- write capture ----------
        def fake_delete_and_insert(conn, df, table, where):
            captured["writes"].append({"df": df, "table": table, "where": where})

        # ---------- mapping ----------
        fake_mapping = {
            "djycjjkj":  "puzsjjkj",
            "puxtfhyc":  "putdsjfh",
            "pugfzclyc": "gfsscl",
            "pufdzclyc": "fdsscl",
            "puwld":     "pusjwld",
        }
        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_correction_index_map.return_value = fake_mapping

        with patch.object(runner_mod, "get_config", return_value=cfg), \
             patch.object(runner_mod, "get_connection") as mconn, \
             patch.object(runner_mod, "_read_model_type", side_effect=fake_model_type), \
             patch.object(runner_mod, "_read_base_params", side_effect=fake_base_params), \
             patch.object(runner_mod, "_load_row", side_effect=fake_load_row), \
             patch.object(runner_mod, "delete_and_insert", side_effect=fake_delete_and_insert):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = runner_mod.run_boundary_correction(
                model_id=42, predict_date="2026-06-25", dry_run=dry_run,
            )
        return result, captured

    def test_day_model_writes_five_rows(self):
        result, captured = self._patched_run(model_type="day")
        assert result == {"status": "success", "errorMsg": ""}
        assert len(captured["writes"]) == 5

    def test_dry_run_skips_writes(self):
        result, captured = self._patched_run(model_type="day", dry_run=True)
        assert result["status"] == "success"
        assert captured["writes"] == []

    def test_dayprev_model_short_circuits_success(self):
        result, captured = self._patched_run(model_type="dayPrev")
        assert result["status"] == "success"
        assert captured["writes"] == []
        assert "dayPrev" in result["errorMsg"] or "day" in result["errorMsg"]

    def test_idempotency_key_includes_index_code_and_correction_type(self):
        _, captured = self._patched_run(model_type="day")
        for w in captured["writes"]:
            where = w["where"]
            assert "model_id = 42" in where
            assert "data_date = '2026-06-25'" in where
            assert "correction_type = 2" in where
            assert "index_code = '" in where
        # Key MUST not include algorithm or data_type — daily_detail
        # is a per-index table, not a per-algorithm table.
        for w in captured["writes"]:
            assert "algorithm" not in w["where"]

    def test_written_correction_type(self):
        _, captured = self._patched_run(model_type="day")
        for w in captured["writes"]:
            row = w["df"].iloc[0]
            assert int(row["correction_type"]) == 2

    def test_written_has_predict_date_today(self):
        """predict_date should be set to today (trigger date)."""
        import datetime
        today = datetime.date.today().strftime("%Y-%m-%d")
        _, captured = self._patched_run(model_type="day")
        for w in captured["writes"]:
            row = w["df"].iloc[0]
            assert str(row["predict_date"]) == today

    def test_written_row_index_code_matches_forecast_code(self):
        _, captured = self._patched_run(model_type="day")
        written_codes = {w["df"].iloc[0]["index_code"] for w in captured["writes"]}
        assert written_codes == {
            "djycjjkj", "puxtfhyc", "pugfzclyc", "pufdzclyc", "puwld",
        }

    def test_corrected_value_uses_stat_mean3(self):
        """With forecast=100, actual=110 across 3 history days,
        correction is +10 and corrected forecast is 110.
        """
        _, captured = self._patched_run(model_type="day")
        for w in captured["writes"]:
            row = w["df"].iloc[0]
            # data0015 is the first data column on 96-point cadence
            assert row["data0015"] == pytest.approx(110.0)

    def test_no_forecast_rows_fails(self):
        """All history missing → 0 days, correction returns forecast itself.
        But predict_date forecast is also missing → all pairs skipped → fail.
        """
        # `history_present=False` means _load_row returns None for non-predict dates
        # AND for predict_date too (the lambda short-circuits on any non-2026-06-25 date,
        # but here we override more aggressively: return None always)
        with patch.object(runner_mod, "_load_row", return_value=None), \
             patch.object(runner_mod, "_read_model_type", return_value="day"), \
             patch.object(runner_mod, "_read_base_params", return_value={"point": "96"}), \
             patch.object(runner_mod, "get_config") as mcfg, \
             patch.object(runner_mod, "get_connection") as mconn:
            mcfg.return_value.get_db_connection_params.return_value = {}
            mcfg.return_value.get_correction_index_map.return_value = {
                "djycjjkj": "puzsjjkj",
            }
            mconn.return_value.__enter__.return_value = MagicMock()
            result = runner_mod.run_boundary_correction(42, "2026-06-25")
        assert result["status"] == "failed"
        assert "缺失" in result["errorMsg"]

    def test_today_present_no_history_skips_and_fails(self):
        """Regression (云南 actual-value sync missing): forecast row exists
        on predict_date but D-1~D-3 history is entirely absent.

        The old bug wrote a verbatim copy of the forecast as a
        correction_type=2 row and reported success.  The fixed contract:
        no rows written, status=failed, errorMsg mentions history.
        """
        result, captured = self._patched_run(
            model_type="day", history_present=False,
        )
        assert result["status"] == "failed"
        assert "历史" in result["errorMsg"]
        assert captured["writes"] == []

    def test_partial_history_single_day_still_corrects(self):
        """Only D-1 carries (forecast, actual) rows — stat_mean3 must use
        that single day instead of skipping the pair.
        """
        forecast_codes = {"djycjjkj", "puxtfhyc", "pugfzclyc", "pufdzclyc", "puwld"}

        def fake_load_row(conn, code, date, data_cols):
            if date == "2026-06-24":          # D-1: both sides present
                if code in forecast_codes:
                    return np.full(len(data_cols), 100.0)
                return np.full(len(data_cols), 110.0)
            if date == "2026-06-25" and code in forecast_codes:
                return np.full(len(data_cols), 100.0)   # today's forecast
            return None                       # D-2 / D-3 missing

        captured = {"writes": []}

        def fake_delete_and_insert(conn, df, table, where):
            captured["writes"].append({"df": df, "table": table, "where": where})

        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_correction_index_map.return_value = {
            "djycjjkj": "puzsjjkj", "puxtfhyc": "putdsjfh",
            "pugfzclyc": "gfsscl", "pufdzclyc": "fdsscl", "puwld": "pusjwld",
        }

        with patch.object(runner_mod, "get_config", return_value=cfg), \
             patch.object(runner_mod, "get_connection") as mconn, \
             patch.object(runner_mod, "_read_model_type", return_value="day"), \
             patch.object(runner_mod, "_read_base_params", return_value={"point": "96"}), \
             patch.object(runner_mod, "_load_row", side_effect=fake_load_row), \
             patch.object(runner_mod, "delete_and_insert", side_effect=fake_delete_and_insert):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = runner_mod.run_boundary_correction(42, "2026-06-25")

        assert result == {"status": "success", "errorMsg": ""}
        assert len(captured["writes"]) == 5
        for w in captured["writes"]:
            row = w["df"].iloc[0]
            assert row["data0015"] == pytest.approx(110.0)  # 100 + (110-100)

    def test_empty_mapping_fails(self):
        cfg = MagicMock()
        cfg.get_db_connection_params.return_value = {}
        cfg.get_correction_index_map.return_value = {}
        with patch.object(runner_mod, "get_config", return_value=cfg), \
             patch.object(runner_mod, "get_connection") as mconn, \
             patch.object(runner_mod, "_read_model_type", return_value="day"):
            mconn.return_value.__enter__.return_value = MagicMock()
            result = runner_mod.run_boundary_correction(42, "2026-06-25")
        assert result["status"] == "failed"
        assert "映射" in result["errorMsg"]


class TestCorrectOnePairNoHistory:
    """Direct unit tests for the zero-history skip contract."""

    def test_zero_history_returns_none_not_copy(self):
        """history_pairs == [] must yield None (skip), never the raw forecast.

        stat_mean3 itself returns the forecast verbatim on zero history —
        that fallback is correct per-slot math, but the runner must not
        mistake it for a real correction.
        """
        def fake_load_row(conn, code, date, data_cols):
            if date == "2026-06-25":        # today's forecast present
                return np.full(len(data_cols), 100.0)
            return None                     # all history days missing

        with patch.object(runner_mod, "_load_row", side_effect=fake_load_row):
            out = runner_mod._correct_one_pair(
                conn=None,
                forecast_code="djycjjkj",
                actual_code="puzsjjkj",
                predict_date="2026-06-25",
                data_cols=[f"data{i:04d}" for i in range(15, 96 * 15, 15)],
            )
        assert out is None
