# -*- coding: utf-8 -*-
"""Tests for ``src.db.data_rules`` — column name helpers."""

import pytest

from src.db.data_rules import (
    validate_data_point,
    get_relevant_data_columns,
    get_detail_column_mapping,
    get_all_columns,
    get_data_columns,
    get_training_detail_columns,
    get_predict_detail_columns,
    resolve_data_point,
)


# ---------------------------------------------------------------------------
# get_all_columns — the canonical 96-column layout
# ---------------------------------------------------------------------------

class TestGetAllColumns:
    def test_count(self):
        """The standardized table has exactly 96 columns."""
        assert len(get_all_columns()) == 96

    def test_first_and_last(self):
        """First column is data0015 (00:15), last is data2400 (24:00)."""
        cols = get_all_columns()
        assert cols[0] == "data0015"
        assert cols[-1] == "data2400"

    def test_no_data0000(self):
        """The schema explicitly excludes data0000."""
        assert "data0000" not in get_all_columns()

    def test_contains_data2400(self):
        """End-of-day settlement column must be present."""
        assert "data2400" in get_all_columns()

    def test_detail_aliases_match(self):
        """training_detail/predict_detail share the same 96-column layout."""
        assert get_training_detail_columns() == get_all_columns()
        assert get_predict_detail_columns() == get_all_columns()


# ---------------------------------------------------------------------------
# validate_data_point
# ---------------------------------------------------------------------------

class TestValidateDataPoint:
    def test_24_is_valid(self):
        validate_data_point(24)

    def test_48_is_valid(self):
        validate_data_point(48)

    def test_96_is_valid(self):
        validate_data_point(96)

    def test_12_raises(self):
        with pytest.raises(ValueError, match="24"):
            validate_data_point(12)

    def test_0_raises(self):
        with pytest.raises(ValueError):
            validate_data_point(0)


# ---------------------------------------------------------------------------
# get_relevant_data_columns
# ---------------------------------------------------------------------------

class TestGetRelevantDataColumns:
    def test_24_point_count(self):
        assert len(get_relevant_data_columns(24)) == 24

    def test_24_point_start_end(self):
        cols = get_relevant_data_columns(24)
        assert cols[0] == "data0100"
        assert cols[-1] == "data2400"

    def test_24_point_hourly(self):
        """All 24-point columns are XX00 (top of hour)."""
        for c in get_relevant_data_columns(24):
            assert c.endswith("00"), f"{c} is not on-the-hour"

    def test_48_point_count(self):
        assert len(get_relevant_data_columns(48)) == 48

    def test_48_point_start_end(self):
        cols = get_relevant_data_columns(48)
        assert cols[0] == "data0030"
        assert cols[-1] == "data2400"

    def test_48_point_half_hour_only(self):
        """48-point columns are XX00 or XX30."""
        for c in get_relevant_data_columns(48):
            assert c[6:] in ("00", "30"), f"{c} is not a half-hour marker"

    def test_96_point_count(self):
        assert len(get_relevant_data_columns(96)) == 96

    def test_96_point_start_end(self):
        cols = get_relevant_data_columns(96)
        assert cols[0] == "data0015"
        assert cols[-1] == "data2400"

    def test_96_point_identical_to_all_columns(self):
        """96-point IS the full canonical column list."""
        assert get_relevant_data_columns(96) == get_all_columns()

    def test_subset_of_all_columns_24(self):
        all_cols = set(get_all_columns())
        for c in get_relevant_data_columns(24):
            assert c in all_cols

    def test_subset_of_all_columns_48(self):
        all_cols = set(get_all_columns())
        for c in get_relevant_data_columns(48):
            assert c in all_cols

    def test_invalid_data_point_raises(self):
        with pytest.raises(ValueError):
            get_relevant_data_columns(12)


# ---------------------------------------------------------------------------
# get_data_columns (legacy convenience wrapper)
# ---------------------------------------------------------------------------

class TestGetDataColumns:
    def test_returns_tuple(self):
        cols, sql_str = get_data_columns(48)
        assert cols == get_relevant_data_columns(48)
        assert sql_str == ",".join(cols)

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            get_data_columns(12)


# ---------------------------------------------------------------------------
# get_detail_column_mapping
# ---------------------------------------------------------------------------

class TestGetDetailColumnMapping:
    def test_24_length(self):
        assert len(get_detail_column_mapping(24)) == 24

    def test_24_values(self):
        """24-point mapping: [3, 7, 11, ..., 95] (detail_cols[3]=data0100)."""
        m = get_detail_column_mapping(24)
        assert m[0] == 3
        assert m[1] == 7
        assert m[-1] == 95

    def test_24_step_of_four(self):
        m = get_detail_column_mapping(24)
        for i in range(1, len(m)):
            assert m[i] - m[i - 1] == 4

    def test_48_length(self):
        assert len(get_detail_column_mapping(48)) == 48

    def test_48_values(self):
        """48-point mapping: [1, 3, 5, ..., 95]."""
        m = get_detail_column_mapping(48)
        assert m[0] == 1
        assert m[1] == 3
        assert m[-1] == 95

    def test_48_odd_only(self):
        for m in get_detail_column_mapping(48):
            assert m % 2 == 1

    def test_96_length(self):
        assert len(get_detail_column_mapping(96)) == 96

    def test_96_identity(self):
        """96-point mapping is identity [0, 1, ..., 95]."""
        m = get_detail_column_mapping(96)
        assert m == list(range(96))

    def test_roundtrip_24(self):
        detail = get_training_detail_columns()
        relevant = get_relevant_data_columns(24)
        m = get_detail_column_mapping(24)
        for i in range(24):
            assert detail[m[i]] == relevant[i]

    def test_roundtrip_48(self):
        detail = get_training_detail_columns()
        relevant = get_relevant_data_columns(48)
        m = get_detail_column_mapping(48)
        for i in range(48):
            assert detail[m[i]] == relevant[i]

    def test_roundtrip_96(self):
        detail = get_training_detail_columns()
        relevant = get_relevant_data_columns(96)
        m = get_detail_column_mapping(96)
        for i in range(96):
            assert detail[m[i]] == relevant[i]

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            get_detail_column_mapping(12)


# ---------------------------------------------------------------------------
# resolve_data_point
# ---------------------------------------------------------------------------

class TestResolveDataPoint:
    def test_l1_explicit_wins(self):
        """base_params.point=48 beats row_data_point=96."""
        dp = resolve_data_point({"point": "48"}, row_data_point="96")
        assert dp == 48

    def test_l1_invalid_falls_to_l2(self):
        """Garbage in base_params skips to L2."""
        dp = resolve_data_point({"point": "not-a-number"}, row_data_point="48")
        assert dp == 48

    def test_l1_unsupported_falls_to_l2(self):
        """point=12 invalid (not in {24,48,96}) → L2."""
        dp = resolve_data_point({"point": "12"}, row_data_point="24")
        assert dp == 24

    def test_l2_row_metadata(self):
        """No base_params.point → use row_data_point."""
        dp = resolve_data_point({}, row_data_point="48")
        assert dp == 48

    def test_l2_int_row_value(self):
        """row_data_point can be an int."""
        dp = resolve_data_point({}, row_data_point=24)
        assert dp == 24

    def test_l2_invalid_falls_to_default(self):
        """Bogus row_data_point → fall to default."""
        dp = resolve_data_point({}, row_data_point="garbage")
        assert dp == 96

    def test_l2_unsupported_falls_to_default(self):
        """row_data_point=12 invalid → fall to default."""
        dp = resolve_data_point({}, row_data_point="12", default=48)
        assert dp == 48

    def test_l3_default_when_no_data(self):
        """Everything missing → default."""
        assert resolve_data_point({}, row_data_point=None) == 96

    def test_l3_custom_default(self):
        assert resolve_data_point({}, row_data_point=None, default=48) == 48

    def test_l3_invalid_default_coerced(self):
        """Bad default (12) coerced to 96."""
        assert resolve_data_point({}, row_data_point=None, default=12) == 96

    def test_none_base_params(self):
        """base_params=None is treated as 'unspecified'."""
        assert resolve_data_point(None, row_data_point="48") == 48
