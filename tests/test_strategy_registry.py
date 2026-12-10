# -*- coding: utf-8 -*-
"""Tests for the Phase 5 strategy registry."""
import pandas as pd
import pytest

from src.modeling.strategies.registry import (
    DEFAULT_CORRECTION_STRATEGY,
    create_weather_provider,
    get_boundary_method,
    has_correction_strategy,
    list_boundary_methods,
)
from src.modeling.long_term import boundary_methods
from src.modeling.long_term.weather import pg_provider  # noqa: F401  (registers pg provider)


class TestBoundaryMethodRegistry:
    def test_default_methods_registered(self):
        for name in ("mean3", "mean7", "median7", "weighted_mean3", "same_weekday", "latest"):
            assert name in list_boundary_methods()
        fn = get_boundary_method("mean3")
        assert callable(fn)

    def test_dispatch_returns_curve(self):
        dates = pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"])
        history = pd.DataFrame({
            "data_date": dates,
            "data0100": [1.0, 2.0, 3.0],
            "data0200": [1.5, 2.5, 3.5],
        })
        pred = boundary_methods.compute_boundary_curve(
            history, "2026-06-08", ["data0100", "data0200"], "mean3", "mean7"
        )
        assert pred is not None
        assert pred.method_used == "mean3"

    def test_unknown_method_falls_back_chain(self):
        history = pd.DataFrame({
            "data_date": pd.to_datetime(["2026-06-01"]),
            "data0100": [1.0],
        })
        pred = boundary_methods.compute_boundary_curve(
            history, "2026-06-08", ["data0100"], "no_such_method", "mean7"
        )
        assert pred is not None
        assert pred.method_used == "mean7"


class TestWeatherProviderRegistry:
    def test_pg_provider_registered(self):
        provider = create_weather_provider("pg")
        assert provider is not None
        assert provider.schema


class TestCorrectionStrategyRegistry:
    def test_builtin_strategies_registered(self):
        from src.modeling.strategies import list_correction_strategies

        assert {"stat_mean3", "external_model"} <= set(list_correction_strategies())
        assert has_correction_strategy("stat_mean3")
        assert has_correction_strategy(DEFAULT_CORRECTION_STRATEGY)

    def test_unknown_raises(self):
        from src.common.errors import ConfigError
        from src.modeling.strategies.registry import get_correction_strategy
        with pytest.raises(ConfigError):
            get_correction_strategy("does_not_exist")
