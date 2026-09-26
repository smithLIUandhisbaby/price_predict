# -*- coding: utf-8 -*-
"""Integration tests for the training orchestrator."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.modeling import trainer as trainer_mod
from src.modeling.trainer import (
    _build_datasets,
    _split_dataset,
    _regroup_predictions_by_date,
    _create_model,
    _read_base_params,
    _resolve_train_ratio,
)
from src.db.data_rules import (
    get_all_columns, get_relevant_data_columns, get_training_detail_columns,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_wide_df():
    """Create a minimal wide-format DataFrame matching the original table."""
    dates = ["2026-01-01", "2026-01-02", "2026-01-03"]
    data_cols = get_relevant_data_columns(96)  # data0015..data2400
    rows = []
    for d in dates:
        rows.append({
            "index_code": "TARGET",
            "data_date": d,
            **{c: str(float(i + 1) * 10.0) for i, c in enumerate(data_cols)},
        })
        rows.append({
            "index_code": "FEAT_A",
            "data_date": d,
            **{c: str(float(i + 1) * 5.0) for i, c in enumerate(data_cols)},
        })
        rows.append({
            "index_code": "FEAT_B",
            "data_date": d,
            **{c: str(float(i + 1) * 3.0) for i, c in enumerate(data_cols)},
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# _build_datasets tests
# ---------------------------------------------------------------------------

class TestBuildDatasets:
    """Tests for _build_datasets()."""

    def test_output_shapes(self, sample_wide_df):
        """X, y, dates have correct shapes."""
        X, y, dates = _build_datasets(sample_wide_df, "TARGET", ["FEAT_A", "FEAT_B"])
        # 3 dates × 96 points = 288 samples (minus any NaN rows)
        assert X.shape[0] == y.shape[0]
        assert X.shape[0] == len(dates)
        assert X.shape[1] == 2  # FEAT_A, FEAT_B
        assert X.dtype == np.float64
        assert y.dtype == np.float64

    def test_no_nan_in_output(self, sample_wide_df):
        """Output contains no NaN values."""
        X, y, dates = _build_datasets(sample_wide_df, "TARGET", ["FEAT_A", "FEAT_B"])
        assert not np.any(np.isnan(X))
        assert not np.any(np.isnan(y))

    def test_missing_feature_handled(self, sample_wide_df):
        """Missing feature code is silently dropped."""
        X, y, dates = _build_datasets(sample_wide_df, "TARGET", ["NONEXISTENT"])
        assert X.shape[1] == 0  # no features matched

    def test_missing_target_raises(self, sample_wide_df):
        """Missing target code raises ValueError."""
        with pytest.raises(ValueError, match="not found"):
            _build_datasets(sample_wide_df, "NONEXISTENT", ["FEAT_A"])

    def test_return_time_slots_48_point(self):
        """return_time_slots=True returns correct slots for target 48-point data."""
        data_cols_96 = get_relevant_data_columns(96)
        data_cols_48 = get_relevant_data_columns(48)
        rows = []
        for d in ["2026-01-01", "2026-01-02"]:
            # Target: only 48-point non-null
            row = {"index_code": "TARGET", "data_date": d}
            for c in data_cols_96:
                row[c] = str(1.0) if c in data_cols_48 else None
            rows.append(row)
            # Features: 96-point (all columns populated)
            rows.append({
                "index_code": "FEAT_A", "data_date": d,
                **{c: str(2.0) for c in data_cols_96},
            })
        raw_df = pd.DataFrame(rows)

        X, y, dates, slots = _build_datasets(
            raw_df, "TARGET", ["FEAT_A"], return_time_slots=True,
        )

        # Should have 2 dates × 48 target slots = 96 samples
        assert X.shape[0] == 96
        assert y.shape[0] == 96
        assert len(slots) == 96
        # Slots should be in canonical 48-point order
        expected_slots = list(data_cols_48) * 2
        assert list(slots) == expected_slots


# ---------------------------------------------------------------------------
# _split_dataset tests
# ---------------------------------------------------------------------------

class TestSplitDataset:
    """Tests for _split_dataset()."""

    def test_chronological_split(self):
        """Earlier dates go to train, later to test."""
        rng = np.random.RandomState(42)
        n = 200
        X = rng.randn(n, 2)
        y = rng.randn(n)
        # 2 dates: first 100 samples = date1, last 100 = date2
        dates = np.array(["2026-01-01"] * 100 + ["2026-01-02"] * 100)

        X_train, X_test, y_train, y_test, dates_train, dates_test = \
            _split_dataset(X, y, dates, train_ratio=0.5)

        # With 2 dates and ratio 0.5, 1 date for train, 1 for test
        assert len(X_train) == 100
        assert len(X_test) == 100
        # All train dates should be "2026-01-01"
        assert all(str(d)[:10] == "2026-01-01" for d in dates_train)
        # All test dates should be "2026-01-02"
        assert all(str(d)[:10] == "2026-01-02" for d in dates_test)

    def test_single_date(self):
        """Single date: all data goes to train."""
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array([10.0, 20.0])
        dates = np.array(["2026-01-01", "2026-01-01"])

        X_train, X_test, y_train, y_test, dates_train, dates_test = \
            _split_dataset(X, y, dates, train_ratio=0.8)

        assert len(X_train) == 2
        assert len(X_test) == 0

    def test_split_preserves_time_slots(self):
        """time_slots are split with same masks as X/y."""
        X = np.ones((200, 2))
        y = np.ones(200)
        dates = np.array(["2026-01-01"] * 100 + ["2026-01-02"] * 100)
        slots = np.array([f"data{i:04d}" for i in range(200)])

        result = _split_dataset(X, y, dates, 0.5, time_slots=slots)

        assert len(result) == 8  # 6 orig + 2 slot arrays
        _, _, _, _, _, _, slots_train, slots_test = result
        assert len(slots_train) == 100
        assert len(slots_test) == 100
        assert slots_train[0] == "data0000"
        assert slots_test[0] == "data0100"


# ---------------------------------------------------------------------------
# _regroup_predictions_by_date tests
# ---------------------------------------------------------------------------

class TestRegroupPredictions:
    """Tests for _regroup_predictions_by_date()."""

    def test_regroup_shape(self):
        """Output has correct number of rows and columns."""
        detail_cols = get_training_detail_columns()
        # 2 dates × 96 points each (data0015..data2400)
        n_per_date = len(detail_cols)
        dates = np.array(
            ["2026-01-01"] * n_per_date + ["2026-01-02"] * n_per_date,
        )
        y_pred = np.arange(len(dates), dtype=np.float64)

        df = _regroup_predictions_by_date(y_pred, dates)

        assert len(df) == 2
        assert "data_date" in df.columns
        # Should have data_date + 96 data columns
        assert len(df.columns) == 1 + n_per_date
        # data0000 should NOT be present
        assert "data0000" not in df.columns
        # data2400 SHOULD be present
        assert "data2400" in df.columns

    def test_regroup_values_preserved(self):
        """Values are correctly placed in columns."""
        detail_cols = get_training_detail_columns()
        n_per_date = len(detail_cols)
        dates = np.array(["2026-01-01"] * n_per_date)
        y_pred = np.array([float(i) for i in range(n_per_date)])

        df = _regroup_predictions_by_date(y_pred, dates)

        assert len(df) == 1
        # First column should be first prediction value
        assert df.iloc[0][detail_cols[0]] == 0.0
        # Last column (data2400) should be last prediction value
        assert df.iloc[0][detail_cols[-1]] == float(n_per_date - 1)

    def test_regroup_partial_day(self):
        """Day with fewer than 96 points still produces a valid row."""
        dates = np.array(["2026-01-01"] * 10)
        y_pred = np.arange(10, dtype=np.float64)

        df = _regroup_predictions_by_date(y_pred, dates)

        assert len(df) == 1
        # Only 10 columns should be filled; rest are missing
        detail_cols = get_training_detail_columns()
        filled = df.iloc[0].notna().sum()
        assert filled == 11  # data_date + 10 data cols

    # ------------------------------------------------------------------
    # 48-point regroup tests
    # ------------------------------------------------------------------

    def test_regroup_48_point_shape(self):
        """48-point: 2 dates x 48 predictions each -> 2 rows."""
        detail_cols = get_training_detail_columns()
        n_per_date = 48
        dates = np.array(
            ["2026-01-01"] * n_per_date + ["2026-01-02"] * n_per_date,
        )
        y_pred = np.arange(len(dates), dtype=np.float64)

        df = _regroup_predictions_by_date(y_pred, dates, data_point=48)

        assert len(df) == 2
        assert "data_date" in df.columns
        assert "data0000" not in df.columns
        assert "data2400" in df.columns

    def test_regroup_48_point_mapping(self):
        """48-point: prediction[0] -> detail_cols[1] (data0030)."""
        detail_cols = get_training_detail_columns()
        dates = np.array(["2026-01-01"] * 48)
        y_pred = np.array([float(i) for i in range(48)])

        df = _regroup_predictions_by_date(y_pred, dates, data_point=48)

        assert len(df) == 1
        # prediction[0] (0.0) -> data0030 -> detail_cols[1]
        assert df.iloc[0][detail_cols[1]] == 0.0
        # prediction[1] (1.0) -> data0100 -> detail_cols[3]
        assert df.iloc[0][detail_cols[3]] == 1.0
        # prediction[47] (47.0) -> data2400 -> detail_cols[95]
        assert df.iloc[0][detail_cols[95]] == 47.0
        # detail_cols[0] (data0015) should be empty for 48-point
        assert pd.isna(df.iloc[0][detail_cols[0]])

    # ------------------------------------------------------------------
    # time_slot-preserving regroup tests (mixed-cadence fix)
    # ------------------------------------------------------------------

    def test_regroup_with_slots_48_point(self):
        """time_slots: target 48-point predictions go to correct columns."""
        detail_cols = get_training_detail_columns()
        relevant_48 = get_relevant_data_columns(48)
        # 1 date, 48 predictions with exact target slots
        dates = np.array(["2026-01-01"] * 48)
        slots = np.array(relevant_48)
        y_pred = np.arange(48, dtype=np.float64)

        df = _regroup_predictions_by_date(
            y_pred, dates, data_point=48, time_slots=slots,
        )

        assert len(df) == 1
        # prediction[0] -> data0030 -> detail_cols[1]
        assert df.iloc[0][detail_cols[1]] == 0.0
        # prediction[1] -> data0100 -> detail_cols[3]
        assert df.iloc[0][detail_cols[3]] == 1.0
        # prediction[47] -> data2400 -> detail_cols[95]
        assert df.iloc[0][detail_cols[95]] == 47.0
        # data0015 (detail_cols[0]) should NOT be set
        assert pd.isna(df.iloc[0][detail_cols[0]])

    def test_regroup_with_slots_skips_extra_slots(self):
        """time_slots outside target data_point are skipped with warning."""
        detail_cols = get_training_detail_columns()
        # Target is 48-point, but one slot is data0015 (only valid for 96)
        dates = np.array(["2026-01-01"] * 2)
        slots = np.array(["data0030", "data0015"])
        y_pred = np.array([10.0, 20.0])

        df = _regroup_predictions_by_date(
            y_pred, dates, data_point=48, time_slots=slots,
        )

        assert len(df) == 1
        # data0030 gets prediction 0
        assert df.iloc[0]["data0030"] == 10.0
        # data0015 should remain NaN (it was skipped)
        assert pd.isna(df.iloc[0].get("data0015"))

    def test_regroup_with_slots_no_positional_shift(self):
        """time_slots: missing middle slot does not shift predictions."""
        detail_cols = get_training_detail_columns()
        dates = np.array(["2026-01-01"] * 2)
        slots = np.array(["data0030", "data0130"])
        y_pred = np.array([10.0, 20.0])

        df = _regroup_predictions_by_date(
            y_pred, dates, data_point=48, time_slots=slots,
        )

        assert len(df) == 1
        # data0030 gets first prediction
        assert df.iloc[0]["data0030"] == 10.0
        # data0130 gets second prediction
        assert df.iloc[0]["data0130"] == 20.0
        # data0100 (which would be the middle slot) should be NaN
        assert pd.isna(df.iloc[0].get("data0100"))

    def test_regroup_with_slots_mixed_48_96(self):
        """Simulate the bug scenario: target 48-point, features 96-point.
        _build_datasets drops target-NaN rows, leaving 48/day; regroup
        with time_slots must place them at correct 48-point columns."""
        detail_cols = get_training_detail_columns()
        relevant_48 = get_relevant_data_columns(48)
        # 2 dates, 48 predictions each, with exact 48-point slots
        dates = np.array(
            ["2026-01-01"] * 48 + ["2026-01-02"] * 48,
        )
        slots = np.array(list(relevant_48) * 2)
        y_pred = np.arange(96, dtype=np.float64)

        df = _regroup_predictions_by_date(
            y_pred, dates, data_point=48, time_slots=slots,
        )

        assert len(df) == 2
        # Day 1: prediction[0] -> data0030
        assert df.iloc[0]["data0030"] == 0.0
        # Day 1: prediction[47] -> data2400
        assert df.iloc[0]["data2400"] == 47.0
        # Day 1: data0015 should be NaN
        assert pd.isna(df.iloc[0]["data0015"])
        # Day 2: prediction[48] -> data0030 (offset by 48)
        assert df.iloc[1]["data0030"] == 48.0
        # Day 2: prediction[95] -> data2400
        assert df.iloc[1]["data2400"] == 95.0


# ---------------------------------------------------------------------------
# _create_model tests
# ---------------------------------------------------------------------------

class TestCreateModel:
    """Tests for _create_model() factory."""

    def test_algorithm_1_creates_gbr(self):
        """algorithm=1 returns GBRModel instance."""
        from src.modeling.models.gbr_model import GBRModel
        model = _create_model(1, {"n_estimators": 10})
        assert isinstance(model, GBRModel)

    def test_algorithm_2_creates_gbr(self):
        """algorithm=2 returns GBRModel instance."""
        from src.modeling.models.gbr_model import GBRModel
        model = _create_model(2, {"n_estimators": 20})
        assert isinstance(model, GBRModel)

    def test_algorithm_4_creates_lightgbm(self):
        from src.modeling.models.lightgbm_model import LightGBMModel
        model = _create_model(4, {"n_estimators": 10})
        assert isinstance(model, LightGBMModel)

    def test_algorithm_6_creates_random_forest(self):
        from src.modeling.models.random_forest_model import RandomForestModel
        model = _create_model(6, {"n_estimators": 10})
        assert isinstance(model, RandomForestModel)

    def test_algorithm_7_creates_isotonic_short(self):
        from src.modeling.models.isotonic_short_model import IsotonicShortTermModel
        model = _create_model(7, {"increasing": True})
        assert isinstance(model, IsotonicShortTermModel)

    def test_algorithm_minus_one_creates_long_short_fusion(self):
        from src.modeling.ensemble.long_short_fusion import LongShortFusionModel
        model = _create_model(-1, {"error_eps": 0.01})
        assert isinstance(model, LongShortFusionModel)

    def test_reserved_algorithm_3_raises(self):
        """algorithm=3 is reserved for future XGBoost, not implemented yet."""
        with pytest.raises(ValueError, match="Unsupported algorithm"):
            _create_model(3, {})

    def test_unknown_algorithm_raises(self):
        """Unknown algorithm raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported algorithm"):
            _create_model(99, {})


# ---------------------------------------------------------------------------
# _resolve_train_ratio / _read_base_params tests
# ---------------------------------------------------------------------------

class TestResolveTrainRatio:
    """train_split is the canonical DB key; train_ratio is a legacy alias.

    Regression guard for the bug where a stale ``train_ratio`` row (e.g.
    ``"0.80"``) blocked the canonical ``train_split`` via a fragile
    string ``== "0.8"`` comparison.
    """

    def test_train_split_primary(self):
        assert _resolve_train_ratio({"train_split": "0.95"}) == 0.95

    def test_train_ratio_legacy_fallback(self):
        assert _resolve_train_ratio({"train_ratio": "0.95"}) == 0.95

    def test_stale_train_ratio_does_not_shadow_train_split(self):
        params = {"train_split": "0.95", "train_ratio": "0.80"}
        assert _resolve_train_ratio(params) == 0.95

    def test_default_when_neither_present(self):
        assert _resolve_train_ratio({}) == 0.8

    def test_accepts_numeric_value(self):
        assert _resolve_train_ratio({"train_split": 0.95}) == 0.95


class TestReadBaseParamsTrainSplit:
    """_read_base_params surfaces the DB's train_split without shadowing."""

    def _read(self, rows):
        df = pd.DataFrame(rows, columns=["para_name", "para_value"])
        with patch.object(trainer_mod, "query_to_dataframe", return_value=df):
            return trainer_mod._read_base_params(MagicMock(), 1)

    def test_train_split_passes_through(self):
        params = self._read([{"para_name": "train_split", "para_value": "0.95"}])
        assert params["train_split"] == "0.95"
        assert _resolve_train_ratio(params) == 0.95

    def test_train_split_not_defaulted_to_mask_legacy_ratio(self):
        """train_split must NOT be defaulted to 0.8 — that would mask a
        legacy train_ratio.  Only DB-provided keys surface."""
        params = self._read([{"para_name": "train_ratio", "para_value": "0.95"}])
        assert "train_split" not in params
        assert _resolve_train_ratio(params) == 0.95

    def test_algorithm_hyperparam_defaults_still_present(self):
        params = self._read([{"para_name": "train_split", "para_value": "0.95"}])
        assert params["alpha"] == "0.01"
        assert params["max_iter"] == "200"
        assert params["iter_step"] == "10"


# ---------------------------------------------------------------------------
# Runtime algorithms (7 / -1): no offline training, placeholder artifacts only
# ---------------------------------------------------------------------------

_FUSION_SETTINGS = {
    "enabled": True,
    "short_feature": "F1",
    "short_train_fallback_days": 2,
    "min_train_points": 48,
    "stuck_unique_ratio": 0.5,
    "isotonic_increasing": True,
    "error_window_days": 5,
    "error_eps": 0.01,
    "short_weight_floor": 0.0,
    "short_weight_cap": 1.0,
    "interval_quantiles": [0.05, 0.95],
}


class TestRuntimeAlgorithmBranch:
    """``train.py --algorithm 7/-1`` 写提示性训练产物，不启动离线训练。

    -1 额外做训练视图评估（best-effort）：长期腿同款 LGBM loss 曲线 +
    测试集逐日融合回放（accuracy + ``biz_price_model_training_detail``
    明细，与离线训练产物同表同构，docs/浙江算法改造.md §3.2）。
    """

    _CURVE = [(1, 0.50), (2, 0.30), (3, 0.25)]
    _ACC = 0.9

    def _cfg(self, settings):
        cfg = MagicMock()
        cfg.get_long_short_fusion_settings.return_value = settings
        return cfg

    def _detail_df(self):
        col = get_relevant_data_columns(96)[0]
        return pd.DataFrame([{"data_date": "2026-01-01", col: 100.0}])

    def _full_eval(self):
        return trainer_mod._FusionEvalResult(
            loss_history=self._CURVE,
            accuracy=self._ACC,
            detail_df=self._detail_df(),
            test_days=["2026-01-01"],
            n_test_valid=1,
            data_point=96,
        )

    @staticmethod
    def _empty_eval():
        return trainer_mod._FusionEvalResult()

    def _run(self, algorithm, settings=None, dry_run=False,
             eval_result=None, write_error=None):
        """Run the runtime branch with all DB touchpoints mocked.

        *eval_result* stubs ``_compute_fusion_training_eval``；-1 未显式
        指定时默认用完整评估产物（覆盖"评估成功"主路径），
        ``_empty_eval()`` 模拟评估整体失败的占位路径。*write_error*
        注入训练记录写入异常（delete_and_insert 抛错）。
        """
        cfg = self._cfg(_FUSION_SETTINGS if settings is None else settings)
        if eval_result is None and algorithm == -1:
            eval_result = self._full_eval()
        mdi = MagicMock(
            side_effect=write_error) if write_error else MagicMock()
        with patch.object(trainer_mod, "get_config", return_value=cfg), \
             patch.object(trainer_mod, "get_connection") as mconn, \
             patch.object(trainer_mod, "TrainingLogger") as mtlog, \
             patch.object(trainer_mod, "delete_where") as mdel, \
             patch.object(trainer_mod, "delete_and_insert", new=mdi), \
             patch.object(trainer_mod, "insert_dataframe") as minsert, \
             patch.object(
                 trainer_mod, "_compute_fusion_training_eval",
                 return_value=eval_result,
             ) as meval:
            result = trainer_mod.run_train(1, algorithm, dry_run=dry_run)
        return SimpleNamespace(
            result=result, mconn=mconn, mtlog=mtlog, mdel=mdel, mdi=mdi,
            minsert=minsert, meval=meval,
        )

    def test_algorithm_7_writes_placeholder_training_row(self):
        r = self._run(7)
        assert r.result == {"status": "success", "errorMsg": ""}
        r.mconn.assert_called_once()
        r.meval.assert_not_called()

        r.mdi.assert_called_once()
        conn, training_df, table, where = r.mdi.call_args[0]
        assert table == trainer_mod.TABLE_TRAINING
        assert where == "model_id = 1 AND algorithm = 7"
        row = training_df.iloc[0]
        assert row["model_id"] == 1
        assert row["algorithm"] == 7
        assert row["accuracy"] is None
        assert row["run_status"] == "completed"
        assert row["model_path"] is None
        r.minsert.assert_not_called()

        assert r.mtlog.return_value.finish.call_count == 1

    def test_algorithm_minus_one_success_without_pkl(self):
        """v2：长期腿为运行时重训 LGBM，-1 不要求离线长期 pkl。"""
        r = self._run(-1)
        assert r.result == {"status": "success", "errorMsg": ""}
        r.meval.assert_called_once()
        r.mdi.assert_called_once()
        assert r.mdi.call_args[0][3] == "model_id = 1 AND algorithm = -1"

    def test_stale_loss_curve_and_detail_rows_cleared(self):
        """旧算法时代（7=HistoricalMean、-1=Stacking）的过期行须被清除。"""
        r = self._run(-1)
        deleted = [(c[0][1], c[0][2]) for c in r.mdel.call_args_list]
        assert (
            trainer_mod.TABLE_TRAINING_LOSS_CURVE,
            "model_id = 1 AND algorithm = '-1'",
        ) in deleted
        assert (
            trainer_mod.TABLE_TRAINING_DETAIL,
            "model_id = 1 AND algorithm = -1",
        ) in deleted

    def test_missing_settings_section_fails(self):
        r = self._run(7, settings={})
        assert r.result["status"] == "failed"
        assert "配置缺失" in r.result["errorMsg"]
        r.mconn.assert_not_called()
        r.mdel.assert_not_called()
        r.mdi.assert_not_called()
        # 失败也写训练日志（与离线训练失败路径一致）
        assert r.mtlog.return_value.finish.call_count == 1

    def test_dry_run_skips_all_writes(self):
        r = self._run(-1, dry_run=True)
        assert r.result == {"status": "success", "errorMsg": ""}
        # dry-run 仍做训练视图评估（compute-only），但不做任何写入
        r.meval.assert_called_once()
        r.mconn.assert_not_called()
        r.mdel.assert_not_called()
        r.mdi.assert_not_called()
        r.minsert.assert_not_called()
        r.mtlog.return_value.finish.assert_not_called()

    def test_db_write_failure_returns_failed(self):
        r = self._run(-1, write_error=RuntimeError("boom"))
        assert r.result["status"] == "failed"
        assert "boom" in r.result["errorMsg"]
        assert r.mtlog.return_value.finish.call_count == 1

    # -- -1 训练视图评估产物写入 ------------------------------------------

    def test_algorithm_minus_one_writes_test_set_detail_and_accuracy(self):
        """测试集回放走与离线训练同构的写入：accuracy + 逐日明细。"""
        r = self._run(-1)
        assert r.result == {"status": "success", "errorMsg": ""}

        conn, training_df, table, where = r.mdi.call_args[0]
        assert table == trainer_mod.TABLE_TRAINING
        row = training_df.iloc[0]
        assert row["accuracy"] == pytest.approx(self._ACC)
        assert row["run_status"] == "completed"
        assert row["model_path"] is None

        detail_calls = [
            c for c in r.minsert.call_args_list
            if c[0][2] == trainer_mod.TABLE_TRAINING_DETAIL
        ]
        assert len(detail_calls) == 1
        detail_df = detail_calls[0][0][1]
        assert list(detail_df["model_id"]) == [1]
        assert list(detail_df["algorithm"]) == [-1]
        assert "data_date" in detail_df.columns

    def test_algorithm_minus_one_writes_lgbm_loss_curve(self):
        """-1 训练视图展示长期腿同款 LGBM 的 loss 曲线。"""
        r = self._run(-1)
        assert r.result == {"status": "success", "errorMsg": ""}

        curve_calls = [
            c for c in r.minsert.call_args_list
            if c[0][2] == trainer_mod.TABLE_TRAINING_LOSS_CURVE
        ]
        assert len(curve_calls) == 1
        conn, df, table = curve_calls[0][0]
        assert len(df) == len(self._CURVE)
        assert list(df["algorithm"]) == ["-1"] * len(self._CURVE)
        assert list(df["epoch_val"]) == [e for e, _ in self._CURVE]
        assert list(df["loss_val"]) == pytest.approx(
            [v for _, v in self._CURVE])
        # 先清除旧曲线行，再写新曲线
        loss_deletes = [
            c for c in r.mdel.call_args_list
            if c[0][1] == trainer_mod.TABLE_TRAINING_LOSS_CURVE
        ]
        assert len(loss_deletes) == 2
        assert all(c[0][2] == "model_id = 1 AND algorithm = '-1'"
                   for c in loss_deletes)

    def test_algorithm_minus_one_no_curve_when_lgbm_unavailable(self):
        """曲线生成失败/历史不足：不写曲线，测试集产物仍正常落库。"""
        ev = trainer_mod._FusionEvalResult(
            accuracy=self._ACC,
            detail_df=self._detail_df(),
            test_days=["2026-01-01"],
            n_test_valid=1,
            data_point=96,
        )
        r = self._run(-1, eval_result=ev)
        assert r.result == {"status": "success", "errorMsg": ""}
        curve_calls = [
            c for c in r.minsert.call_args_list
            if c[0][2] == trainer_mod.TABLE_TRAINING_LOSS_CURVE
        ]
        assert curve_calls == []
        r.mdi.assert_called_once()
        assert r.mdi.call_args[0][1].iloc[0]["accuracy"] == pytest.approx(
            self._ACC)

    def test_algorithm_minus_one_eval_failure_writes_placeholder(self):
        """评估整体失败（best-effort）：占位行 accuracy=NULL，仍 success。"""
        r = self._run(-1, eval_result=self._empty_eval())
        assert r.result == {"status": "success", "errorMsg": ""}
        r.mdi.assert_called_once()
        conn, training_df, table, where = r.mdi.call_args[0]
        assert table == trainer_mod.TABLE_TRAINING
        assert where == "model_id = 1 AND algorithm = -1"
        row = training_df.iloc[0]
        assert row["accuracy"] is None
        assert row["run_status"] == "completed"
        assert row["model_path"] is None
        r.minsert.assert_not_called()

    def test_emergency_switch_routes_to_emergency_eval(self):
        """emergency_short_only=true → -1 走应急保序评估，无 loss 曲线。"""
        settings = dict(_FUSION_SETTINGS, emergency_short_only=True)
        ev = trainer_mod._FusionEvalResult(
            accuracy=self._ACC,
            detail_df=self._detail_df(),
            test_days=["2026-01-01"],
            n_test_valid=1,
            data_point=96,
        )
        with patch.object(
            trainer_mod, "get_config", return_value=self._cfg(settings),
        ), \
             patch.object(trainer_mod, "get_connection") as mconn, \
             patch.object(trainer_mod, "TrainingLogger") as mtlog, \
             patch.object(trainer_mod, "delete_where") as mdel, \
             patch.object(trainer_mod, "delete_and_insert") as mdi, \
             patch.object(trainer_mod, "insert_dataframe") as minsert, \
             patch.object(
                 trainer_mod, "_compute_emergency_short_training_eval",
                 return_value=ev,
             ) as me_em, \
             patch.object(
                 trainer_mod, "_compute_fusion_training_eval",
             ) as me_fu:
            result = trainer_mod.run_train(1, -1)
        assert result == {"status": "success", "errorMsg": ""}
        me_em.assert_called_once()
        me_fu.assert_not_called()
        # 应急评估无 loss 曲线 → 不写曲线行；测试集明细照常写入
        curve_calls = [
            c for c in minsert.call_args_list
            if c[0][2] == trainer_mod.TABLE_TRAINING_LOSS_CURVE
        ]
        assert curve_calls == []
        detail_calls = [
            c for c in minsert.call_args_list
            if c[0][2] == trainer_mod.TABLE_TRAINING_DETAIL
        ]
        assert len(detail_calls) == 1
        assert mdi.call_args[0][1].iloc[0]["accuracy"] == pytest.approx(
            self._ACC)


# ---------------------------------------------------------------------------
# _fusion_training_eval: long-leg loss curve + test-set fusion replay
# ---------------------------------------------------------------------------

class TestFusionTrainingEval:
    """_fusion_training_eval（-1 训练视图评估；DB 读全部打桩后的纯逻辑）。

    合成 16 天 (目标 T, 短特征 F1) 曲线：train_split=0.8 → 留出尾部
    4 个测试日，逐日重放融合预测（短期腿当日拟合 + 长期腿 [起点,
    D-1] 重训 + 在线逆误差权重）。
    """

    N_DAYS = 16

    def _raw_df(self):
        cols = get_relevant_data_columns(96)
        rows = []
        for d in range(self.N_DAYS):
            day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
            slots = np.arange(96)
            target = 300 + 80 * np.sin(2 * np.pi * slots / 96) + 30 * (d % 3)
            feature = 0.6 * target + 15 * np.sin(2 * np.pi * slots / 48 + d)
            for code, curve in (("T", target), ("F1", feature)):
                rows.append({
                    "index_code": code,
                    "data_date": day.strftime("%Y-%m-%d"),
                    **{c: float(v) for c, v in zip(cols, curve)},
                })
        return pd.DataFrame(rows)

    def _stub_db(self, monkeypatch, train_split="0.8"):
        monkeypatch.setattr(
            trainer_mod, "_read_model_config",
            lambda conn, model_id: {"target_code": "T", "time_slots": []},
        )
        monkeypatch.setattr(
            trainer_mod, "_read_base_params",
            lambda conn, model_id: {"train_split": train_split},
        )
        monkeypatch.setattr(
            trainer_mod, "_probe_target_row_data_point",
            lambda conn, code, slots: 96,
        )
        monkeypatch.setattr(
            trainer_mod, "_load_data",
            lambda conn, codes, slots, data_point=96: self._raw_df(),
        )

    def test_replay_writes_loss_curve_accuracy_and_detail(self, monkeypatch):
        self._stub_db(monkeypatch)
        result = trainer_mod._fusion_training_eval(None, 1, _FUSION_SETTINGS)

        # 长期腿 LGBM loss 曲线：分段 in-sample MSE，可用
        assert result.loss_history and len(result.loss_history) >= 2
        assert all(np.isfinite(v) for _, v in result.loss_history)

        # 测试集：16 天 * 0.8 → 留出尾部 4 天，全部回放成功
        assert len(result.test_days) == 4
        assert result.n_test_valid == 4
        assert result.accuracy is not None
        assert 0.0 < result.accuracy <= 1.0

        # 明细：每天一行，96 个槽位全部有预测值
        assert result.detail_df is not None
        assert len(result.detail_df) == 4
        assert sorted(result.detail_df["data_date"]) == sorted(
            result.test_days)
        for _, row in result.detail_df.iterrows():
            filled = [
                c for c in get_relevant_data_columns(96)
                if not pd.isna(row[c])
            ]
            assert len(filled) == 96

    def test_no_test_days_when_train_split_full(self, monkeypatch):
        self._stub_db(monkeypatch, train_split="1.0")
        result = trainer_mod._fusion_training_eval(None, 1, _FUSION_SETTINGS)

        assert result.loss_history  # 曲线仍生成
        assert result.test_days == []
        assert result.n_test_valid == 0
        assert result.accuracy is None
        assert result.detail_df is None

    def test_replay_failure_degrades_to_loss_curve_only(self, monkeypatch):
        """回放异常不影响 loss 曲线产物（best-effort 分层降级）。"""
        self._stub_db(monkeypatch)
        with patch.object(
            trainer_mod, "simulate_fusion_backtest",
            side_effect=RuntimeError("replay boom"),
        ):
            result = trainer_mod._fusion_training_eval(
                None, 1, _FUSION_SETTINGS)
        assert result.loss_history
        assert result.accuracy is None
        assert result.detail_df is None


# ---------------------------------------------------------------------------
# _emergency_short_training_eval (emergency_short_only=true)
# ---------------------------------------------------------------------------

class TestEmergencyShortTrainingEval:
    """应急保序测试集回放（``emergency_short_only`` 开启时 -1 的评估）。

    与融合评估同口径切分（train_split 留出尾部天），但每个测试日按
    应急生产语义重放：前 ``EMERGENCY_FIT_DAYS`` 天池化拟合保序模型
    → 当天特征曲线预测。无长期腿、无 loss 曲线。
    """

    N_DAYS = 16

    def _raw_df(self):
        cols = get_relevant_data_columns(96)
        rows = []
        for d in range(self.N_DAYS):
            day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
            slots = np.arange(96)
            target = 300 + 80 * np.sin(2 * np.pi * slots / 96) + 30 * (d % 3)
            feature = 0.6 * target + 15 * np.sin(2 * np.pi * slots / 48 + d)
            for code, curve in (("T", target), ("F1", feature)):
                rows.append({
                    "index_code": code,
                    "data_date": day.strftime("%Y-%m-%d"),
                    **{c: float(v) for c, v in zip(cols, curve)},
                })
        return pd.DataFrame(rows)

    def _stub_db(self, monkeypatch, raw_df=None, train_split="0.8"):
        monkeypatch.setattr(
            trainer_mod, "_read_model_config",
            lambda conn, model_id: {"target_code": "T", "time_slots": []},
        )
        monkeypatch.setattr(
            trainer_mod, "_read_base_params",
            lambda conn, model_id: {"train_split": train_split},
        )
        monkeypatch.setattr(
            trainer_mod, "_probe_target_row_data_point",
            lambda conn, code, slots: 96,
        )
        if raw_df is None:
            raw_df = self._raw_df()
        monkeypatch.setattr(
            trainer_mod, "_load_data",
            lambda conn, codes, slots, data_point=96: raw_df,
        )

    def test_replay_writes_accuracy_and_detail(self, monkeypatch):
        self._stub_db(monkeypatch)
        result = trainer_mod._emergency_short_training_eval(
            None, 1, _FUSION_SETTINGS)

        # 应急模式无长期腿 loss 曲线
        assert not result.loss_history

        # 16 天 * 0.8 → 留出尾部 4 天，全部回放成功
        assert len(result.test_days) == 4
        assert result.n_test_valid == 4
        assert result.accuracy is not None
        assert 0.0 < result.accuracy <= 1.0

        # 明细：每天一行，96 个槽位全部有预测值
        assert result.detail_df is not None
        assert len(result.detail_df) == 4
        assert sorted(result.detail_df["data_date"]) == sorted(
            result.test_days)
        for _, row in result.detail_df.iterrows():
            filled = [
                c for c in get_relevant_data_columns(96)
                if not pd.isna(row[c])
            ]
            assert len(filled) == 96

    def test_no_test_days_when_train_split_full(self, monkeypatch):
        self._stub_db(monkeypatch, train_split="1.0")
        result = trainer_mod._emergency_short_training_eval(
            None, 1, _FUSION_SETTINGS)

        assert result.test_days == []
        assert result.n_test_valid == 0
        assert result.accuracy is None
        assert result.detail_df is None

    def test_test_day_with_missing_feature_skipped(self, monkeypatch):
        """测试日特征曲线整条缺失 → 该日跳过，其余测试日照常评估。"""
        raw = self._raw_df()
        last_day = raw["data_date"].max()
        raw = raw[
            ~((raw["index_code"] == "F1") & (raw["data_date"] == last_day))
        ]
        self._stub_db(monkeypatch, raw_df=raw)

        result = trainer_mod._emergency_short_training_eval(
            None, 1, _FUSION_SETTINGS)

        assert len(result.test_days) == 4
        assert result.n_test_valid == 3
        assert result.accuracy is not None
        assert len(result.detail_df) == 3
        assert last_day not in set(result.detail_df["data_date"])

    def test_all_test_days_unvalid_writes_nothing(self, monkeypatch):
        """全部测试日特征缺失 → 无有效输出，不写测试集产物。"""
        raw = self._raw_df()
        test_start = pd.Timestamp("2026-01-01") + pd.Timedelta(days=12)
        raw = raw[
            ~((raw["index_code"] == "F1")
              & (raw["data_date"] >= test_start.strftime("%Y-%m-%d")))
        ]
        self._stub_db(monkeypatch, raw_df=raw)

        result = trainer_mod._emergency_short_training_eval(
            None, 1, _FUSION_SETTINGS)

        assert len(result.test_days) == 4
        assert result.n_test_valid == 0
        assert result.accuracy is None
        assert result.detail_df is None
