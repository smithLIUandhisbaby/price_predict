# -*- coding: utf-8 -*-
"""Integration tests for the training orchestrator."""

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

    def test_algorithm_7_creates_historical_mean(self):
        from src.modeling.models.historical_mean_model import HistoricalMeanModel
        model = _create_model(7, {"n_slots": 48})
        assert isinstance(model, HistoricalMeanModel)

    def test_algorithm_minus_one_creates_stacking(self):
        from src.modeling.ensemble.stacking_model import StackingModel
        model = _create_model(-1, {"base_algorithms": [2]})
        assert isinstance(model, StackingModel)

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
